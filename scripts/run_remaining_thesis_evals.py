import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_four_way_comparison import (
    build_resnet,
    compute_smoothed_class_weights,
    deterministic_stratified_split,
    load_preextracted_pred_crops,
)


def extract_panoramic_id(stem: str) -> str:
    """Group multiple lesion crops from the same panoramic image/case together."""
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0].lower() in {"dental", "pano", "panoramic", "case", "img"}:
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


def adaptive_crop_from_mask(img_arr: np.ndarray, mask_arr: np.ndarray, out_size: int = 224, pad_ratio: float = 0.75, min_box: int = 160, max_box: int = 256):
    """Crop around lesion mask centroid with box size adapted to mask extent + context margin."""
    h, w = img_arr.shape[:2]
    bin_m = (mask_arr > 0).astype(np.uint8)
    coords = np.argwhere(bin_m > 0)
    if coords.size > 0:
        min_y, min_x = coords.min(axis=0)
        max_y, max_x = coords.max(axis=0)
        cx = int((int(min_x) + int(max_x) + 1) // 2)
        cy = int((int(min_y) + int(max_y) + 1) // 2)
        bw = max(1, int(max_x - min_x + 1))
        bh = max(1, int(max_y - min_y + 1))
        box = int(round(max(bw, bh) * (1.0 + 2.0 * pad_ratio)))
        box = max(min_box, min(max_box, box))
    else:
        cx, cy = w // 2, h // 2
        box = out_size

    half = box // 2
    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + box, y1 + box

    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)

    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)

    img_patch = img_arr[sy1:sy2, sx1:sx2]
    msk_patch = bin_m[sy1:sy2, sx1:sx2] * 255

    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        img_patch = np.pad(img_patch, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0)
        msk_patch = np.pad(msk_patch, ((pad_t, pad_b), (pad_l, pad_r)), mode="constant", constant_values=0)

    img_resized = Image.fromarray(img_patch).resize((out_size, out_size), resample=Image.BILINEAR)
    msk_resized = Image.fromarray(msk_patch, mode="L").resize((out_size, out_size), resample=Image.NEAREST)
    return img_resized, msk_resized


class FlexibleCropDataset(Dataset):
    def __init__(self, rows, img_dir, mask_dir, img_size=224, mode="rgb_plus_gt_mask", adaptive=False, pred_crop_map=None):
        self.rows = rows
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        self.mode = mode
        self.adaptive = adaptive
        self.pred_crop_map = pred_crop_map or {}
        self.to_tensor = transforms.ToTensor()
        self.resize_rgb = transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR)
        self.resize_msk = transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        stem = Path(str(r["image_filename"])).stem
        img_name = Path(str(r["image_filename"])).name
        mask_name = Path(str(r.get("mask_filename", r["image_filename"]))).name

        gt_img_path = self.img_dir / img_name
        gt_mask_path = self.mask_dir / mask_name

        pred_info = self.pred_crop_map.get(stem, {})
        use_pred = self.mode in {"rgb_pred_loc", "rgb_plus_pred_mask"} and bool(pred_info)
        i_path = Path(pred_info["image"]) if (use_pred and pred_info.get("image")) else gt_img_path
        m_path = Path(pred_info["mask"]) if (use_pred and pred_info.get("mask")) else gt_mask_path

        img_pil = Image.open(i_path).convert("RGB")
        msk_pil = Image.open(m_path).convert("L")

        if self.adaptive:
            img_pil, msk_pil = adaptive_crop_from_mask(
                np.asarray(img_pil), np.asarray(msk_pil), out_size=self.img_size
            )
        else:
            img_pil = self.resize_rgb(img_pil)
            msk_pil = self.resize_msk(msk_pil)

        rgb_t = self.to_tensor(img_pil)
        msk_t = self.to_tensor(msk_pil)

        if self.mode in {"rgb_gt_loc", "rgb_pred_loc"}:
            x = rgb_t
        elif self.mode == "mask_only":
            x = msk_t
        elif self.mode in {"rgb_plus_gt_mask", "rgb_plus_pred_mask"}:
            x = torch.cat([rgb_t, msk_t], dim=0)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        pano_id = extract_panoramic_id(stem)
        return x, int(r["severity_label"]), stem, pano_id


def compute_detailed_metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if len(y_true) else 0.0
    macro_f1 = float(np.mean(f1))
    per_class = {
        str(c): {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, c in enumerate(labels)
    }
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def paired_panoramic_bootstrap(records_a, records_b, num_classes, n_boot=1000, seed=42):
    """
    records_a and records_b: lists of dicts with keys {'pano_id', 'y_true', 'y_pred'}.
    Resamples panoramic image IDs with replacement and computes 95% CIs for A, B, and (A - B).
    """
    rng = np.random.default_rng(seed)
    by_pano_a = defaultdict(list)
    by_pano_b = defaultdict(list)
    for ra, rb in zip(records_a, records_b):
        by_pano_a[ra["pano_id"]].append((ra["y_true"], ra["y_pred"]))
        by_pano_b[rb["pano_id"]].append((rb["y_true"], rb["y_pred"]))

    pano_ids = sorted(by_pano_a.keys())
    if not pano_ids:
        return {}

    labels = list(range(num_classes))
    acc_a, f1_a, acc_b, f1_b, d_acc, d_f1 = [], [], [], [], [], []

    for _ in range(n_boot):
        sampled = rng.choice(pano_ids, size=len(pano_ids), replace=True)
        ya_t, ya_p, yb_t, yb_p = [], [], [], []
        for pid in sampled:
            for yt, yp in by_pano_a[pid]:
                ya_t.append(yt)
                ya_p.append(yp)
            for yt, yp in by_pano_b[pid]:
                yb_t.append(yt)
                yb_p.append(yp)

        a_acc = float(np.mean(np.array(ya_t) == np.array(ya_p)))
        b_acc = float(np.mean(np.array(yb_t) == np.array(yb_p)))
        _, _, a_f1_c, _ = precision_recall_fscore_support(ya_t, ya_p, labels=labels, average=None, zero_division=0)
        _, _, b_f1_c, _ = precision_recall_fscore_support(yb_t, yb_p, labels=labels, average=None, zero_division=0)
        a_mf1 = float(np.mean(a_f1_c))
        b_mf1 = float(np.mean(b_f1_c))

        acc_a.append(a_acc)
        f1_a.append(a_mf1)
        acc_b.append(b_acc)
        f1_b.append(b_mf1)
        d_acc.append(a_acc - b_acc)
        d_f1.append(a_mf1 - b_mf1)

    def ci95(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"mean": float(np.mean(arr)), "ci95_low": float(lo), "ci95_high": float(hi)}

    return {
        "num_panoramic_groups": len(pano_ids),
        "n_bootstrap": n_boot,
        "model_a_accuracy": ci95(acc_a),
        "model_a_macro_f1": ci95(f1_a),
        "model_b_accuracy": ci95(acc_b),
        "model_b_macro_f1": ci95(f1_b),
        "diff_a_minus_b_accuracy": ci95(d_acc),
        "diff_a_minus_b_macro_f1": ci95(d_f1),
    }


def compute_detection_accounting(val_rows, gt_mask_dir, pred_crop_map):
    """
    Quantify missed lesions (GT lesion present with empty/missing predicted mask)
    and false-positive predicted mask components (predicted foreground components without GT overlap).
    """
    gt_mask_dir = Path(gt_mask_dir)
    missed_lesions = 0
    matched_lesions = 0
    total_gt_lesions = 0
    false_positive_components = 0
    total_pred_components = 0
    missing_pred_crops = 0

    for r in val_rows:
        stem = Path(str(r["image_filename"])).stem
        mask_name = Path(str(r.get("mask_filename", r["image_filename"]))).name
        gt_p = gt_mask_dir / mask_name
        pred_info = pred_crop_map.get(stem, {})
        pred_p = Path(pred_info["mask"]) if pred_info.get("mask") else None

        gt_arr = (np.asarray(Image.open(gt_p).convert("L")) > 0) if gt_p.exists() else np.zeros((224, 224), dtype=bool)
        gt_has_lesion = bool(gt_arr.any())
        if gt_has_lesion:
            total_gt_lesions += 1

        if pred_p is None or not pred_p.exists():
            missing_pred_crops += 1
            if gt_has_lesion:
                missed_lesions += 1
            continue

        pred_arr = np.asarray(Image.open(pred_p).convert("L")) > 0
        if pred_arr.shape != gt_arr.shape:
            pred_arr = np.asarray(
                Image.fromarray(pred_arr.astype(np.uint8) * 255).resize((gt_arr.shape[1], gt_arr.shape[0]), resample=Image.NEAREST)
            ) > 0

        if gt_has_lesion:
            if pred_arr.any():
                matched_lesions += 1
            else:
                missed_lesions += 1

        labeled_pred, n_comp = ndimage.label(pred_arr)
        total_pred_components += int(n_comp)
        for comp_id in range(1, n_comp + 1):
            comp_mask = labeled_pred == comp_id
            if not (comp_mask & gt_arr).any():
                false_positive_components += 1

    return {
        "num_val_samples": len(val_rows),
        "missing_pred_crops": missing_pred_crops,
        "total_gt_lesion_samples": total_gt_lesions,
        "matched_lesion_samples": matched_lesions,
        "missed_lesion_samples": missed_lesions,
        "lesion_recall_at_sample_level": float(matched_lesions / total_gt_lesions) if total_gt_lesions else 0.0,
        "total_pred_mask_components": total_pred_components,
        "false_positive_mask_components": false_positive_components,
    }


@torch.no_grad()
def predict_records(model, loader, device):
    model.eval()
    out_recs = []
    for x, y, stems, pano_ids in loader:
        x = x.to(device)
        preds = model(x).argmax(dim=1).cpu().numpy().tolist()
        for s, pid, yt, yp in zip(stems, pano_ids, y.numpy().tolist(), preds):
            out_recs.append({"stem": s, "pano_id": pid, "y_true": int(yt), "y_pred": int(yp)})
    return out_recs


def train_and_eval_config(
    name, mode, train_rows, val_rows, img_dir, mask_dir, img_size, adaptive,
    num_classes, weight_power, epochs, lr, batch_size, device, pred_crop_map=None
):
    in_ch = 1 if mode == "mask_only" else (3 if mode in {"rgb_gt_loc", "rgb_pred_loc"} else 4)
    train_ds = FlexibleCropDataset(train_rows, img_dir, mask_dir, img_size=img_size, mode=mode, adaptive=adaptive, pred_crop_map=pred_crop_map)
    val_ds = FlexibleCropDataset(val_rows, img_dir, mask_dir, img_size=img_size, mode=mode, adaptive=adaptive, pred_crop_map=pred_crop_map)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_resnet(in_channels=in_ch, num_classes=num_classes).to(device)
    weights = compute_smoothed_class_weights([r["severity_label"] for r in train_rows], num_classes=num_classes, power=weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_f1 = -1.0
    best_recs = None
    best_metrics = None

    for _ in range(1, epochs + 1):
        model.train()
        for x, y, _, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        recs = predict_records(model, val_loader, device)
        m = compute_detailed_metrics([r["y_true"] for r in recs], [r["y_pred"] for r in recs], num_classes)
        if m["macro_f1"] >= best_f1:
            best_f1 = m["macro_f1"]
            best_recs = recs
            best_metrics = m

    print(f"[{name}] acc={best_metrics['accuracy']:.4f} | macro_f1={best_metrics['macro_f1']:.4f}", flush=True)
    return best_metrics, best_recs


def main():
    parser = argparse.ArgumentParser(description="Run remaining thesis evaluations: crop sizes/adaptive, 4-way with pred loc, FP/FN accounting, panoramic bootstrap CIs.")
    parser.add_argument("--data_dir", type=Path, default=Path("multi_size_crops"))
    parser.add_argument("--pred_crops_dir", type=Path, default=Path("outputs/pred_crops_224_fold4"))
    parser.add_argument("--splits_json", type=Path, default=Path("nnUNet_preprocessed/Dataset001_DentalCaries/splits_final.json"))
    parser.add_argument("--dc1000_images_dir", type=Path, default=Path("DC1000_dataset/train/images"))
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_power", type=float, default=0.5)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--out_json", type=Path, default=Path("outputs/remaining_thesis_evals.json"))
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.num_threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    df = pd.read_csv(args.data_dir / "dataset_annotations.csv")
    num_classes = int(df["severity_label"].nunique())

    pred_crop_map = load_preextracted_pred_crops(args.pred_crops_dir) if args.pred_crops_dir.exists() else {}
    if pred_crop_map:
        stems = df["image_filename"].astype(str).apply(lambda s: Path(s).stem)
        is_val = stems.isin(set(pred_crop_map.keys()))
        train_rows = df.loc[~is_val].to_dict("records")
        val_rows = df.loc[is_val].to_dict("records")
        split_mode = f"pred_crops_fold_split:{args.pred_crops_dir.name}"
    else:
        train_rows, val_rows = deterministic_stratified_split(df, val_ratio=0.2, seed=args.seed)
        split_mode = f"stratified_80_20_seed_{args.seed}"

    train_stems = {Path(str(r["image_filename"])).stem for r in train_rows}
    val_stems = {Path(str(r["image_filename"])).stem for r in val_rows}
    stem_overlap = sorted(train_stems & val_stems)

    # Also check nnUNet split overlap if splits_json exists
    nnunet_overlap = None
    if args.splits_json.exists():
        splits = json.loads(args.splits_json.read_text())
        if args.fold < len(splits):
            nn_train = set(splits[args.fold].get("train", []))
            nn_val = set(splits[args.fold].get("val", []))
            nnunet_overlap = {
                "nnunet_train_val_case_overlap": sorted(nn_train & nn_val),
                "classification_val_stems_in_nnunet_train": sorted(val_stems & nn_train),
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop224_img = args.data_dir / "crops_224" / "images"
    crop224_msk = args.data_dir / "crops_224" / "masks"

    # 1. Multi-scale (160, 224, 256) + Adaptive crop comparison
    crop_results = {}
    for sz in [160, 224, 256]:
        m, _ = train_and_eval_config(
            f"crop_{sz}", "rgb_plus_gt_mask", train_rows, val_rows,
            args.data_dir / f"crops_{sz}" / "images", args.data_dir / f"crops_{sz}" / "masks",
            img_size=sz, adaptive=False, num_classes=num_classes,
            weight_power=args.weight_power, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device
        )
        crop_results[f"crop_{sz}px"] = m

    m_adap, _ = train_and_eval_config(
        "crop_adaptive_224", "rgb_plus_gt_mask", train_rows, val_rows,
        crop224_img, crop224_msk, img_size=224, adaptive=True, num_classes=num_classes,
        weight_power=args.weight_power, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device
    )
    crop_results["crop_adaptive_224px"] = m_adap

    # 2. Four-way configuration comparison (including predicted-localisation image-only)
    four_way_specs = {
        "rgb_gt_loc": ("rgb_gt_loc", False, pred_crop_map),
        "rgb_plus_gt_mask": ("rgb_plus_gt_mask", False, pred_crop_map),
        "rgb_pred_loc": ("rgb_pred_loc", False, pred_crop_map),
        "rgb_plus_pred_mask": ("rgb_plus_pred_mask", False, pred_crop_map),
    }
    four_way_metrics = {}
    four_way_preds = {}
    for cfg_name, (mode, adap, pmap) in four_way_specs.items():
        m, recs = train_and_eval_config(
            cfg_name, mode, train_rows, val_rows, crop224_img, crop224_msk,
            img_size=224, adaptive=adap, num_classes=num_classes,
            weight_power=args.weight_power, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
            device=device, pred_crop_map=pmap
        )
        four_way_metrics[cfg_name] = m
        four_way_preds[cfg_name] = recs

    # 3. Paired panoramic bootstrap CIs for key comparisons
    bootstrap_comparisons = {
        "rgb_plus_pred_mask_vs_rgb_pred_loc": paired_panoramic_bootstrap(
            four_way_preds["rgb_plus_pred_mask"], four_way_preds["rgb_pred_loc"], num_classes, n_boot=args.n_boot, seed=args.seed
        ),
        "rgb_plus_gt_mask_vs_rgb_gt_loc": paired_panoramic_bootstrap(
            four_way_preds["rgb_plus_gt_mask"], four_way_preds["rgb_gt_loc"], num_classes, n_boot=args.n_boot, seed=args.seed
        ),
        "rgb_plus_gt_mask_vs_rgb_plus_pred_mask": paired_panoramic_bootstrap(
            four_way_preds["rgb_plus_gt_mask"], four_way_preds["rgb_plus_pred_mask"], num_classes, n_boot=args.n_boot, seed=args.seed
        ),
    }

    # 4. Missed lesions & false positives accounting
    detection_accounting = compute_detection_accounting(val_rows, crop224_msk, pred_crop_map)

    # 5. External validation protocols (DENTEX & MD-OPG)
    external_protocols = {
        "DENTEX": {
            "annotation_structure": "Tooth/abnormal-tooth bounding boxes with caries vs. deep caries categories alongside other dental pathology classes.",
            "compatibility_note": "Does not directly map 1:1 to DC1000 severity staging without explicit label harmonization.",
            "proposed_protocol": [
                "Evaluate lesion/tooth localization recall and false positives per radiograph on held-out DENTEX splits.",
                "Evaluate binary caries-depth staging (Caries vs. Deep caries) on detected/GT boxes with class-wise precision, recall, F1, and panoramic/image-level bootstrap CIs."
            ],
        },
        "MD-OPG": {
            "annotation_structure": "Pediatric mixed-dentition panoramic masks with Proximal (P) and Occlusal (O) caries annotations and Smile Zone (Z) context.",
            "compatibility_note": "Captures caries surface type (proximal vs. occlusal) and mixed-dentition anatomy rather than DC1000 severity grades.",
            "proposed_protocol": [
                "Evaluate Stage 1 segmentation Dice/IoU and missed-lesion / false-positive component rates on panoramic and Smile Zone crops.",
                "Evaluate surface-type classification (Proximal vs. Occlusal) with class-wise precision, recall, F1, confusion matrices, and panoramic-level bootstrap CIs."
            ],
        },
    }

    output = {
        "split_mode": split_mode,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "leakage_audit": {
            "train_val_stem_overlap_count": len(stem_overlap),
            "train_val_stem_overlap": stem_overlap,
            "nnunet_split_check": nnunet_overlap,
        },
        "crop_size_and_adaptive_comparison": crop_results,
        "four_way_comparison_with_pred_loc": four_way_metrics,
        "paired_panoramic_bootstrap_cis": bootstrap_comparisons,
        "missed_lesion_and_false_positive_accounting": detection_accounting,
        "external_validation_protocols": external_protocols,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2))
    print(f"Saved remaining evaluation results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
