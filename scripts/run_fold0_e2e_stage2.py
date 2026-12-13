import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_224_3seeds import compute_metrics
from eval_stage1_to_stage2 import build_case_to_filename_map, extract_pred_crops
from train_multiscale import get_model


class PairedCrop4ChDataset(Dataset):
    def __init__(self, rows, img_dir, mask_dir, transform):
        self.rows = rows
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img_name = Path(r["image_filename"]).name
        mask_name = Path(r["mask_filename"]).name
        img = Image.open(self.img_dir / img_name).convert("RGB")
        mask = Image.open(self.mask_dir / mask_name).convert("L")
        x = torch.cat([self.transform(img), self.transform(mask)], dim=0)
        return x, int(r["severity_label"])


@torch.no_grad()
def eval_loader(model, loader, device, num_classes):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
        targets.extend(y.numpy().tolist())
    acc, macro_f1, per_class_f1 = compute_metrics(targets, preds, num_classes)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "num_samples": len(targets),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_val_dir", type=Path, required=True)
    parser.add_argument("--splits_json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--data_dir", type=Path, default=Path("multi_size_crops"))
    parser.add_argument("--dc1000_images_dir", type=Path, default=Path("DC1000_dataset/train/images"))
    parser.add_argument("--pred_crops_dir", type=Path, default=Path("outputs/pred_crops_224_fold0"))
    parser.add_argument("--save_ckpt", type=Path, default=Path("models/resnet50_caries_rgb_mask_f0_224px.pth"))
    parser.add_argument("--out_json", type=Path, default=Path("outputs/e2e_stage1_stage2_fold0.json"))
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    df = pd.read_csv(args.data_dir / "dataset_annotations.csv")
    num_classes = int(df["severity_label"].nunique())

    splits = json.loads(args.splits_json.read_text())
    val_cases = set(splits[args.fold]["val"])
    case_map = build_case_to_filename_map(args.dc1000_images_dir)
    val_stems = {Path(case_map[c]).stem for c in val_cases if c in case_map}

    pred_crop_map = extract_pred_crops(
        args.pred_val_dir, args.dc1000_images_dir, args.pred_crops_dir, crop_size=args.img_size
    )

    df["stem"] = df["image_filename"].apply(lambda s: Path(str(s)).stem)
    train_rows = df[~df["stem"].isin(val_stems)].to_dict("records")
    val_rows = df[df["stem"].isin(val_stems) & df["stem"].isin(pred_crop_map.keys())].to_dict("records")

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    gt_crop_dir = args.data_dir / f"crops_{args.img_size}"
    train_ds = PairedCrop4ChDataset(train_rows, gt_crop_dir / "images", gt_crop_dir / "masks", tfm)
    val_gt_ds = PairedCrop4ChDataset(val_rows, gt_crop_dir / "images", gt_crop_dir / "masks", tfm)
    val_pred_ds = PairedCrop4ChDataset(
        val_rows, args.pred_crops_dir / "images", args.pred_crops_dir / "masks", tfm
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_gt_loader = DataLoader(val_gt_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_pred_loader = DataLoader(val_pred_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        gt_m = eval_loader(model, val_gt_loader, device, num_classes)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | val(rgb+gt_mask) acc={gt_m['accuracy']:.4f} macro_f1={gt_m['macro_f1']:.4f}")
        if gt_m["macro_f1"] >= best_f1:
            best_f1 = gt_m["macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.save_ckpt)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_gt = eval_loader(model, val_gt_loader, device, num_classes)
    final_pred = eval_loader(model, val_pred_loader, device, num_classes)

    result = {
        "fold": args.fold,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "checkpoint": str(args.save_ckpt),
        "rgb_plus_gt_mask": final_gt,
        "rgb_plus_pred_mask": final_pred,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
