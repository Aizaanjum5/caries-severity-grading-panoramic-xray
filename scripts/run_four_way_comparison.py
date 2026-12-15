import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_224_3seeds import compute_metrics


def load_preextracted_pred_crops(pred_crops_dir):
    pred_crops_dir = Path(pred_crops_dir)
    mask_dir = pred_crops_dir / "masks"
    img_dir = pred_crops_dir / "images"
    if not mask_dir.exists():
        return {}

    crop_map = {}
    for mp in sorted(mask_dir.glob("*.png")):
        stem = mp.stem
        ip = img_dir / mp.name
        crop_map[stem] = {
            "mask": str(mp),
            "image": str(ip) if ip.exists() else None,
        }
    return crop_map


def deterministic_stratified_split(df, val_ratio=0.2, seed=42):
    rng = random.Random(seed)
    val_indices = []
    for _, grp in df.groupby("severity_label"):
        idxs = list(grp.index)
        rng.shuffle(idxs)
        k = max(1, int(round(val_ratio * len(idxs))))
        val_indices.extend(idxs[:k])
    val_set = set(val_indices)
    train_df = df.loc[~df.index.isin(val_set)]
    val_df = df.loc[df.index.isin(val_set)]
    return train_df.to_dict("records"), val_df.to_dict("records")


def build_resnet(in_channels, num_classes):
    try:
        model = models.resnet50(weights=None)
    except TypeError:
        model = models.resnet50(pretrained=False)

    old_conv = model.conv1
    if in_channels != 3:
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            if in_channels == 1:
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            elif in_channels == 4:
                new_conv.weight[:, :3, :, :].copy_(old_conv.weight)
                new_conv.weight[:, 3:, :, :].copy_(old_conv.weight.mean(dim=1, keepdim=True))
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        model.conv1 = new_conv

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def compute_smoothed_class_weights(labels, num_classes, power=0.5, min_w=0.2, max_w=8.0):
    counts = Counter(int(x) for x in labels)
    total = float(sum(counts.values()))
    weights = []
    for c in range(num_classes):
        cnt = float(counts.get(c, 1))
        raw_w = (total / (num_classes * max(cnt, 1.0))) ** power
        clamped = max(min_w, min(max_w, raw_w))
        weights.append(clamped)
    return torch.tensor(weights, dtype=torch.float32)


class ConfigCropDataset(Dataset):
    def __init__(self, rows, mode, gt_img_dir, gt_mask_dir, tfm, pred_crop_map=None):
        self.rows = rows
        self.mode = mode
        self.gt_img_dir = Path(gt_img_dir)
        self.gt_mask_dir = Path(gt_mask_dir)
        self.tfm = tfm
        self.pred_crop_map = pred_crop_map or {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        stem = Path(str(r["image_filename"])).stem
        img_name = Path(str(r["image_filename"])).name
        mask_name = Path(str(r.get("mask_filename", r["image_filename"]))).name

        img_path = self.gt_img_dir / img_name
        gt_mask_path = self.gt_mask_dir / mask_name

        if self.mode == "rgb_only":
            img = Image.open(img_path).convert("RGB")
            x = self.tfm(img)
        elif self.mode == "mask_only":
            mask = Image.open(gt_mask_path).convert("L")
            x = self.tfm(mask)
        elif self.mode == "rgb_plus_gt_mask":
            img = Image.open(img_path).convert("RGB")
            mask = Image.open(gt_mask_path).convert("L")
            x = torch.cat([self.tfm(img), self.tfm(mask)], dim=0)
        elif self.mode == "rgb_plus_pred_mask":
            pred_info = self.pred_crop_map.get(stem, {})
            i_path = Path(pred_info["image"]) if pred_info.get("image") else img_path
            m_path = Path(pred_info["mask"]) if pred_info.get("mask") else gt_mask_path
            img = Image.open(i_path).convert("RGB")
            mask = Image.open(m_path).convert("L")
            x = torch.cat([self.tfm(img), self.tfm(mask)], dim=0)
        else:
            raise ValueError("Unsupported mode: {}".format(self.mode))

        return x, int(r["severity_label"])


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
        targets.extend(y.numpy().tolist())
    acc, macro_f1, per_class_f1 = compute_metrics(targets, preds, num_classes)
    pred_counts = dict(sorted(Counter(preds).items()))
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "pred_counts": pred_counts,
        "num_samples": len(targets),
    }


def train_and_eval_mode(mode, train_rows, val_rows, gt_img_dir, gt_mask_dir, tfm, num_classes, args, device, pred_crop_map=None):
    in_ch = 1 if mode == "mask_only" else (3 if mode == "rgb_only" else 4)
    train_ds = ConfigCropDataset(train_rows, mode, gt_img_dir, gt_mask_dir, tfm, pred_crop_map=pred_crop_map)
    val_ds = ConfigCropDataset(val_rows, mode, gt_img_dir, gt_mask_dir, tfm, pred_crop_map=pred_crop_map)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_resnet(in_channels=in_ch, num_classes=num_classes).to(device)
    class_weights = compute_smoothed_class_weights(
        [r["severity_label"] for r in train_rows],
        num_classes=num_classes,
        power=args.weight_power,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    best_metrics = None

    print("\n=== Mode: {} (in_channels={}, weights={}) ===".format(
        mode, in_ch, [round(v, 3) for v in class_weights.cpu().tolist()]
    ), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        val_m = evaluate(model, val_loader, device, num_classes)
        avg_loss = running_loss / max(len(train_ds), 1)
        print(
            "Epoch {:02d}/{:02d} | loss={:.4f} | val_acc={:.4f} | val_macro_f1={:.4f} | pred_counts={}".format(
                epoch, args.epochs, avg_loss, val_m["accuracy"], val_m["macro_f1"], val_m["pred_counts"]
            ),
            flush=True,
        )
        if val_m["macro_f1"] >= best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_metrics = val_m

    if args.save_dir is not None and best_state is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = args.save_dir / "resnet50_{}_{}px.pth".format(mode, args.img_size)
        torch.save(best_state, ckpt_file)

    return best_metrics


def main():
    parser = argparse.ArgumentParser(description="Four-way image-only vs image+mask comparison with class-weighted loss.")
    parser.add_argument("--data_dir", type=Path, default=Path("multi_size_crops"))
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_power", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_threads", type=int, default=8)
    parser.add_argument("--pred_crops_dir", type=Path, default=None)
    parser.add_argument("--modes", nargs="+", default=["rgb_only", "mask_only", "rgb_plus_gt_mask", "rgb_plus_pred_mask"])
    parser.add_argument("--save_dir", type=Path, default=None)
    parser.add_argument("--out_json", type=Path, default=Path("outputs/four_way_comparison_pred_crops.json"))
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.num_threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = pd.read_csv(args.data_dir / "dataset_annotations.csv")
    num_classes = int(df["severity_label"].nunique())
    crop_dir = args.data_dir / "crops_{}".format(args.img_size)
    gt_img_dir = crop_dir / "images"
    gt_mask_dir = crop_dir / "masks"

    pred_crop_map = {}
    if args.pred_crops_dir is not None and args.pred_crops_dir.exists():
        pred_crop_map = load_preextracted_pred_crops(args.pred_crops_dir)

    if pred_crop_map:
        stems = df["image_filename"].astype(str).apply(lambda s: Path(s).stem)
        is_val = stems.isin(set(pred_crop_map.keys()))
        train_rows = df.loc[~is_val].to_dict("records")
        val_rows = df.loc[is_val].to_dict("records")
        split_mode = "pred_crops_fold_split:{}".format(args.pred_crops_dir.name)
    else:
        train_rows, val_rows = deterministic_stratified_split(df, val_ratio=0.2, seed=args.seed)
        split_mode = "stratified_80_20_seed_{}".format(args.seed)

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    device = torch.device("cpu")
    active_modes = list(args.modes)
    if "rgb_plus_pred_mask" in active_modes and not pred_crop_map:
        print("Warning: no predicted crops found at {}; skipping rgb_plus_pred_mask".format(args.pred_crops_dir), flush=True)
        active_modes = [m for m in active_modes if m != "rgb_plus_pred_mask"]

    results = {
        "split_mode": split_mode,
        "pred_crops_dir": str(args.pred_crops_dir) if args.pred_crops_dir else None,
        "num_pred_crops_matched": len(pred_crop_map),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "weight_power": args.weight_power,
        "epochs": args.epochs,
        "configs": {},
    }

    for mode in active_modes:
        res = train_and_eval_mode(
            mode=mode,
            train_rows=train_rows,
            val_rows=val_rows,
            gt_img_dir=gt_img_dir,
            gt_mask_dir=gt_mask_dir,
            tfm=tfm,
            num_classes=num_classes,
            args=args,
            device=device,
            pred_crop_map=pred_crop_map,
        )
        results["configs"][mode] = res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print("\nSaved four-way comparison results to {}".format(args.out_json), flush=True)


if __name__ == "__main__":
    main()
