import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_columns(fieldnames):
    img_candidates = ["image_filename", "image_path", "img_path", "crop_path", "image", "filename"]
    mask_candidates = ["mask_filename", "mask_path", "seg_path", "label_mask_path", "mask"]
    label_candidates = ["severity_label", "label", "class", "severity", "target", "severity_class"]

    img_col = next((c for c in img_candidates if c in fieldnames), None)
    mask_col = next((c for c in mask_candidates if c in fieldnames), None)
    label_col = next((c for c in label_candidates if c in fieldnames), None)

    if not img_col or not mask_col or not label_col:
        raise ValueError(
            "Could not detect required columns. Found: {}".format(list(fieldnames))
        )
    return img_col, mask_col, label_col


def resolve_file_path(raw_path, data_dir, repo_root, img_size=224, kind="images"):
    p = Path(str(raw_path))
    if p.is_absolute() and p.exists():
        return p
    size_dir = data_dir / ("crops_" + str(img_size))
    candidates = [
        repo_root / p,
        data_dir / p,
        size_dir / kind / p.name,
        size_dir / p.name,
        data_dir / kind / p.name,
        data_dir / p.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return size_dir / kind / p.name


def stratified_split(records, test_ratio=0.2, seed=42):
    rng = random.Random(seed)
    by_label = {}
    for rec in records:
        by_label.setdefault(rec["label"], []).append(rec)

    train_recs, eval_recs = [], []
    for lbl in sorted(by_label.keys()):
        group = list(by_label[lbl])
        rng.shuffle(group)
        n_eval = max(1, int(round(len(group) * test_ratio))) if len(group) > 1 else 0
        eval_recs.extend(group[:n_eval])
        train_recs.extend(group[n_eval:])

    rng.shuffle(train_recs)
    rng.shuffle(eval_recs)
    return train_recs, eval_recs


def compute_metrics(y_true, y_pred, num_classes):
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    acc = float(np.mean(y_true_arr == y_pred_arr)) if len(y_true_arr) > 0 else 0.0

    per_class_f1 = []
    for c in range(num_classes):
        tp = float(np.sum((y_true_arr == c) & (y_pred_arr == c)))
        fp = float(np.sum((y_true_arr != c) & (y_pred_arr == c)))
        fn = float(np.sum((y_true_arr == c) & (y_pred_arr != c)))
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class_f1.append(float(f1))

    macro_f1 = float(np.mean(per_class_f1)) if per_class_f1 else 0.0
    return acc, macro_f1, per_class_f1


class CariesCropDataset(Dataset):
    def __init__(self, records, mode, img_size=224, is_train=False):
        self.records = records
        self.mode = mode
        self.img_size = img_size
        self.is_train = is_train
        self.resize = transforms.Resize((img_size, img_size))
        self.hflip_prob = 0.5 if is_train else 0.0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(str(rec["img_path"])).convert("RGB")
        img = self.resize(img)
        img_arr = np.asarray(img, dtype=np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        rgb_chw = np.transpose(img_arr, (2, 0, 1))
        rgb_chw = (rgb_chw - mean) / std

        mask_chw = None
        if self.mode == "rgb_mask":
            mask = Image.open(str(rec["mask_path"])).convert("L")
            mask = self.resize(mask)
            mask_arr = (np.asarray(mask, dtype=np.float32) > 0).astype(np.float32)
            mask_chw = mask_arr[None, :, :]

        if self.is_train and random.random() < self.hflip_prob:
            rgb_chw = np.flip(rgb_chw, axis=2).copy()
            if mask_chw is not None:
                mask_chw = np.flip(mask_chw, axis=2).copy()

        if self.mode == "rgb_mask":
            x = np.concatenate([rgb_chw, mask_chw], axis=0)
        else:
            x = rgb_chw

        return torch.from_numpy(x), int(rec["label"])


def build_resnet50(num_classes, in_channels):
    try:
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
    except Exception:
        try:
            model = models.resnet50(pretrained=True)
        except Exception:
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
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if in_channels > 3:
                mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                for c in range(3, in_channels):
                    new_conv.weight[:, c : c + 1, :, :] = mean_w
        model.conv1 = new_conv

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    all_preds, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_targets.extend(y.numpy().tolist())

    acc, macro_f1, per_class_f1 = compute_metrics(all_targets, all_preds, num_classes)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
    }


def run_single_experiment(
    mode,
    seed,
    train_records,
    eval_records,
    num_classes,
    img_size,
    epochs,
    batch_size,
    lr,
    device,
):
    set_seed(seed)
    in_ch = 4 if mode == "rgb_mask" else 3

    train_ds = CariesCropDataset(train_records, mode=mode, img_size=img_size, is_train=True)
    eval_ds = CariesCropDataset(eval_records, mode=mode, img_size=img_size, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    model = build_resnet50(num_classes=num_classes, in_channels=in_ch).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_metrics = {"accuracy": 0.0, "macro_f1": -1.0, "per_class_f1": []}
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate(model, eval_loader, device, num_classes)
        if metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_metrics = metrics
        print(
            "[{mode} | seed={seed} | epoch={epoch:02d}/{epochs:02d}] "
            "val/test_acc={acc:.4f} macro_f1={f1:.4f}".format(
                mode=mode,
                seed=seed,
                epoch=epoch,
                epochs=epochs,
                acc=metrics["accuracy"],
                f1=metrics["macro_f1"],
            ),
            flush=True,
        )

    out = {"seed": seed, "mode": mode}
    out.update(best_metrics)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="multi_size_crops/dataset_annotations.csv")
    parser.add_argument("--data_dir", type=str, default="multi_size_crops")
    parser.add_argument("--output_dir", type=str, default="outputs/seed_benchmark_224")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    repo_root = Path.cwd()
    data_dir = repo_root / args.data_dir
    out_dir = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_file = repo_root / args.csv_path
    with open(str(csv_file), mode="r", newline="") as f:
        reader = csv.DictReader(f)
        img_col, mask_col, label_col = resolve_columns(reader.fieldnames or [])
        records = []
        for row in reader:
            img_p = resolve_file_path(row[img_col], data_dir, repo_root, args.img_size, "images")
            mask_p = resolve_file_path(row[mask_col], data_dir, repo_root, args.img_size, "masks")
            if img_p.exists():
                records.append({
                    "img_path": img_p,
                    "mask_path": mask_p,
                    "label": int(float(row[label_col])),
                })

    if len(records) == 0:
        raise RuntimeError("No valid image records found. Check --csv_path and --data_dir.")

    max_label = max(r["label"] for r in records)
    num_classes = max_label + 1
    train_records, eval_records = stratified_split(records, test_ratio=0.2, seed=42)
    eval_split_name = "stratified_holdout_20pct"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        "Device: {dev} | Train samples: {tr} | Eval ({sp}) samples: {ev} | Classes: {cl}".format(
            dev=device,
            tr=len(train_records),
            sp=eval_split_name,
            ev=len(eval_records),
            cl=num_classes,
        ),
        flush=True,
    )

    all_runs = []
    summary = {}
    for mode in ["rgb_only", "rgb_mask"]:
        mode_runs = []
        for seed in args.seeds:
            res = run_single_experiment(
                mode=mode,
                seed=seed,
                train_records=train_records,
                eval_records=eval_records,
                num_classes=num_classes,
                img_size=args.img_size,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            mode_runs.append(res)
            all_runs.append(res)

        accs = [r["accuracy"] for r in mode_runs]
        f1s = [r["macro_f1"] for r in mode_runs]
        summary[mode] = {
            "seeds": args.seeds,
            "eval_split": eval_split_name,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "runs": mode_runs,
        }

    report_path = out_dir / "benchmark_224_3seeds.json"
    with open(str(report_path), "w") as f:
        json.dump({"summary": summary, "all_runs": all_runs}, f, indent=2)

    print("\n=== 3-Seed Summary (224px) ===", flush=True)
    for mode, stats in summary.items():
        print(
            "{mode:10s} | Acc: {acc_m:.2f}% +- {acc_s:.2f}% | "
            "Macro-F1: {f1_m:.4f} +- {f1_s:.4f}".format(
                mode=mode,
                acc_m=stats["accuracy_mean"] * 100.0,
                acc_s=stats["accuracy_std"] * 100.0,
                f1_m=stats["macro_f1_mean"],
                f1_s=stats["macro_f1_std"],
            ),
            flush=True,
        )
    print("Saved detailed results to {}".format(report_path), flush=True)


if __name__ == "__main__":
    main()
