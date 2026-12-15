import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label, shift
from sklearn.metrics import accuracy_score, f1_score


def perturb_mask(mask: np.ndarray, variant: str, shift_px: int = 8, morph_ksize: int = 7) -> np.ndarray:
    """Apply a mask shape or perturbation ablation to a binary mask (0 or 255) using numpy/scipy."""
    binary = mask > 127
    h, w = binary.shape

    if variant == "original":
        return (binary.astype(np.uint8)) * 255

    if not np.any(binary):
        return np.zeros((h, w), dtype=np.uint8)

    if variant == "bbox":
        out = np.zeros((h, w), dtype=bool)
        labeled, num_features = label(binary)
        slices = find_objects(labeled, max_label=num_features)
        for slc in slices:
            if slc is not None:
                out[slc] = True
        return out.astype(np.uint8) * 255

    if variant == "ellipse":
        out = np.zeros((h, w), dtype=bool)
        labeled, num_features = label(binary)
        yy, xx = np.ogrid[:h, :w]
        for idx in range(1, num_features + 1):
            comp = labeled == idx
            ys, xs = np.nonzero(comp)
            if len(xs) == 0:
                continue
            area = float(len(xs))
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            # Match bounding-box aspect ratio while preserving component area:
            # For an ellipse with semi-axes a, b and ratio r = b/a: area = pi * a * b = pi * r * a^2
            w_box = max(float(xs.max() - xs.min() + 1), 1.0)
            h_box = max(float(ys.max() - ys.min() + 1), 1.0)
            aspect = h_box / w_box
            a = np.sqrt(area / (np.pi * max(aspect, 1e-3)))
            b = a * aspect
            a = max(a, 1.0)
            b = max(b, 1.0)
            ellipse_mask = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1.0
            out |= ellipse_mask
        return out.astype(np.uint8) * 255

    if variant == "shifted":
        shifted = shift(binary.astype(np.float32), shift=(float(shift_px), float(shift_px)), order=0, mode="constant", cval=0.0)
        return (shifted > 0.5).astype(np.uint8) * 255

    if variant == "eroded":
        struct = np.ones((morph_ksize, morph_ksize), dtype=bool)
        eroded = binary_erosion(binary, structure=struct, iterations=1)
        return eroded.astype(np.uint8) * 255

    if variant == "dilated":
        struct = np.ones((morph_ksize, morph_ksize), dtype=bool)
        dilated = binary_dilation(binary, structure=struct, iterations=1)
        return dilated.astype(np.uint8) * 255

    raise ValueError(f"Unknown mask variant: {variant}")


def load_4ch_checkpoint(ckpt_path: Path, num_classes: int, device: torch.device) -> torch.nn.Module:
    try:
        model = models.resnet50(weights=None)
    except TypeError:
        model = models.resnet50(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    old_conv = model.conv1
    model.conv1 = torch.nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )

    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint ({len(missing)} missing, {len(unexpected)} unexpected keys)")
    model.to(device)
    model.eval()
    return model


def evaluate_variant(
    model: torch.nn.Module,
    df: pd.DataFrame,
    img_dir: Path,
    mask_dir: Path,
    img_size: int,
    variant: str,
    shift_px: int,
    morph_ksize: int,
    device: torch.device,
) -> Dict[str, float]:
    img_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ]
    )

    preds: List[int] = []
    targets: List[int] = []

    with torch.no_grad():
        for _, row in df.iterrows():
            fname = str(row["filename"])
            label_val = int(row["label"])
            img_path = img_dir / fname
            mask_path = mask_dir / fname
            if not img_path.exists() or not mask_path.exists():
                continue

            pil_img = Image.open(img_path).convert("RGB")
            img_t = img_tf(pil_img)

            mask_pil = Image.open(mask_path).convert("L").resize((img_size, img_size), resample=Image.NEAREST)
            raw_mask = np.array(mask_pil, dtype=np.uint8)

            pert = perturb_mask(raw_mask, variant=variant, shift_px=shift_px, morph_ksize=morph_ksize)
            mask_t = torch.from_numpy((pert > 0).astype(np.float32)).unsqueeze(0)

            x = torch.cat([img_t, mask_t], dim=0).unsqueeze(0).to(device)
            logits = model(x)
            pred = int(torch.argmax(logits, dim=1).item())
            preds.append(pred)
            targets.append(label_val)

    acc = float(accuracy_score(targets, preds)) if targets else 0.0
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0)) if targets else 0.0
    return {"samples": len(targets), "accuracy": acc, "macro_f1": macro_f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4-channel ResNet-50 across mask shape & perturbation ablations.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to trained 4-channel ResNet-50 checkpoint")
    parser.add_argument("--img_dir", type=Path, required=True, help="Directory of crop RGB images")
    parser.add_argument("--mask_dir", type=Path, required=True, help="Directory of original binary masks")
    parser.add_argument("--labels_csv", type=Path, required=True, help="CSV with filename and severity/label columns")
    parser.add_argument("--filename_col", type=str, default="filename")
    parser.add_argument("--label_col", type=str, default="severity")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--shift_px", type=int, default=8)
    parser.add_argument("--morph_ksize", type=int, default=7)
    parser.add_argument("--out_json", type=Path, default=Path("outputs/mask_ablations.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(args.labels_csv)
    df = pd.DataFrame({"filename": meta[args.filename_col].astype(str), "label": meta[args.label_col].astype(int)})

    model = load_4ch_checkpoint(args.ckpt, num_classes=args.num_classes, device=device)
    variants = ["original", "bbox", "ellipse", "shifted", "eroded", "dilated"]

    summary: Dict[str, Dict[str, float]] = {}
    for var in variants:
        res = evaluate_variant(
            model=model,
            df=df,
            img_dir=args.img_dir,
            mask_dir=args.mask_dir,
            img_size=args.img_size,
            variant=var,
            shift_px=args.shift_px,
            morph_ksize=args.morph_ksize,
            device=device,
        )
        summary[var] = res
        print(f"{var:<10} | n={res['samples']:<4} | acc={res['accuracy']:.4f} | macro_f1={res['macro_f1']:.4f}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved ablation results to {args.out_json}")


if __name__ == "__main__":
    main()
