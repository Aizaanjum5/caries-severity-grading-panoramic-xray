from PIL import Image
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_224_3seeds import (
    CariesCropDataset,
    build_resnet50,
    evaluate,
    resolve_columns,
    resolve_file_path,
)


def build_case_to_filename_map(dc1000_images_dir: Path) -> dict[str, str]:
    images = sorted(
        f for f in os.listdir(dc1000_images_dir)
        if os.path.isfile(dc1000_images_dir / f)
    )
    return {f"Dental_{idx:03d}": name for idx, name in enumerate(images, start=1)}


def crop_center_square(arr: np.ndarray, cx: int, cy: int, size: int, border_val=0) -> np.ndarray:
    h, w = arr.shape[:2]
    half = size // 2
    x1 = cx - half
    y1 = cy - half
    x2 = x1 + size
    y2 = y1 + size

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    sx1 = max(0, x1)
    sy1 = max(0, y1)
    sx2 = min(w, x2)
    sy2 = min(h, y2)

    patch = arr[sy1:sy2, sx1:sx2]
    if any(p > 0 for p in (pad_top, pad_bottom, pad_left, pad_right)):
        if arr.ndim == 2:
            pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
        else:
            pad_width = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
        patch = np.pad(patch, pad_width, mode="constant", constant_values=border_val)
    if patch.shape[:2] != (size, size):
        resample = Image.NEAREST if arr.ndim == 2 else Image.BILINEAR
        patch = np.asarray(Image.fromarray(patch).resize((size, size), resample=resample))
    return patch


def extract_pred_crops(
    pred_val_dir: Path,
    dc1000_images_dir: Path,
    out_crops_dir: Path,
    crop_size: int = 224,
) -> dict[str, dict[str, Path]]:
    case_map = build_case_to_filename_map(dc1000_images_dir)
    img_out = out_crops_dir / "images"
    mask_out = out_crops_dir / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    pred_mask_paths = sorted(pred_val_dir.glob("Dental_*.png"))
    created = {}

    for pm_path in pred_mask_paths:
        case_id = pm_path.stem
        orig_name = case_map.get(case_id)
        if not orig_name:
            continue

        img_path = dc1000_images_dir / orig_name
        if not img_path.exists():
            continue

        img = np.asarray(Image.open(img_path).convert("RGB"))
        pred_mask = np.asarray(Image.open(pm_path).convert("L"))
        if img.size == 0 or pred_mask.size == 0:
            continue

        if pred_mask.shape[:2] != img.shape[:2]:
            pred_mask = np.asarray(
                Image.fromarray(pred_mask).resize((img.shape[1], img.shape[0]), resample=Image.NEAREST)
            )

        bin_mask = (pred_mask > 0).astype(np.uint8) * 255
        fg_coords = np.argwhere(bin_mask > 0)

        if fg_coords.size > 0:
            min_y, min_x = fg_coords.min(axis=0)
            max_y, max_x = fg_coords.max(axis=0)
            cx = int((int(min_x) + int(max_x) + 1) // 2)
            cy = int((int(min_y) + int(max_y) + 1) // 2)
        else:
            cx = img.shape[1] // 2
            cy = img.shape[0] // 2

        crop_img = crop_center_square(img, cx, cy, crop_size, border_val=0)
        crop_mask = crop_center_square(bin_mask, cx, cy, crop_size, border_val=0)

        out_name = Path(orig_name).stem + ".png"
        dst_img = img_out / out_name
        dst_mask = mask_out / out_name
        Image.fromarray(crop_img).save(dst_img)
        Image.fromarray(crop_mask, mode="L").save(dst_mask)
        created[Path(orig_name).stem] = {"img_path": dst_img, "mask_path": dst_mask}

    return created


def load_records(csv_path: Path, repo_root: Path, img_size: int = 224):
    data_dir = csv_path.parent
    records = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        img_col, mask_col, label_col = resolve_columns(reader.fieldnames or [])
        for row in reader:
            img_p = resolve_file_path(row[img_col], data_dir, repo_root, img_size=img_size, kind="images")
            gt_mask_p = resolve_file_path(row[mask_col], data_dir, repo_root, img_size=img_size, kind="masks")
            label = int(float(row[label_col]))
            records.append({
                "stem": Path(row[img_col]).stem,
                "gt_img_path": img_p,
                "gt_mask_path": gt_mask_p,
                "label": label,
            })
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 classifier using nnUNetv2 predicted masks")
    parser.add_argument("--pred_val_dir", type=Path, required=True)
    parser.add_argument("--splits_json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--csv_path", type=Path, default=Path("multi_size_crops/dataset_annotations.csv"))
    parser.add_argument("--dc1000_images_dir", type=Path, default=Path("DC1000_dataset/train/images"))
    parser.add_argument("--pred_crops_dir", type=Path, default=Path("outputs/pred_crops_224_fold0"))
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out_json", type=Path, default=Path("outputs/e2e_stage1_stage2_fold0.json"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    pred_crop_map = extract_pred_crops(
        args.pred_val_dir, args.dc1000_images_dir, args.pred_crops_dir, crop_size=args.img_size
    )

    splits = json.loads(args.splits_json.read_text())
    val_cases = set(splits[args.fold]["val"])
    case_map = build_case_to_filename_map(args.dc1000_images_dir)
    allowed_stems = {Path(case_map[c]).stem for c in val_cases if c in case_map}

    all_records = load_records(args.csv_path, repo_root, img_size=args.img_size)
    eval_records = [
        r for r in all_records
        if r["stem"] in allowed_stems and r["stem"] in pred_crop_map
    ]

    num_classes = len({r["label"] for r in all_records})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = [
        {**r, "img_path": r["gt_img_path"], "mask_path": r["gt_mask_path"]}
        for r in eval_records
    ]
    pred_records = [
        {
            **r,
            "img_path": pred_crop_map[r["stem"]]["img_path"],
            "mask_path": pred_crop_map[r["stem"]]["mask_path"],
        }
        for r in eval_records
    ]

    ds_gt = CariesCropDataset(gt_records, mode="rgb_mask", img_size=args.img_size, is_train=False)
    ds_pred = CariesCropDataset(pred_records, mode="rgb_mask", img_size=args.img_size, is_train=False)
    loader_gt = DataLoader(ds_gt, batch_size=args.batch_size, shuffle=False)
    loader_pred = DataLoader(ds_pred, batch_size=args.batch_size, shuffle=False)

    results = {"fold": args.fold, "num_eval_samples": len(eval_records), "models": []}
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model = build_resnet50(num_classes=num_classes, in_channels=4).to(device)
        model.load_state_dict(state)
        model.eval()

        m_gt = evaluate(model, loader_gt, device, num_classes)
        m_pred = evaluate(model, loader_pred, device, num_classes)
        results["models"].append({
            "checkpoint": str(ckpt_path),
            "rgb_plus_gt_mask": m_gt,
            "rgb_plus_pred_mask": m_pred,
        })

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
