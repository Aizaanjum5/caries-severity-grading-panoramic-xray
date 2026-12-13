import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


def flatten_numeric_metrics(obj: Any, prefix: str = "") -> Dict[str, float]:
    """Recursively extract numeric (int/float, non-bool) fields with dotted keys."""
    out: Dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_numeric_metrics(v, key))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if math.isfinite(float(obj)):
            out[prefix] = float(obj)
    return out


def mean_std(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    # Sample std (ddof=1) for n > 1; 0.0 if single value
    if n > 1:
        var = sum((x - mean) ** 2 for x in values) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate 5-fold end-to-end Stage 2 JSON results into mean ± std."
    )
    parser.add_argument(
        "--outputs_dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing e2e_stage1_stage2_fold{0..4}.json",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Fold indices to aggregate (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--save_json",
        type=Path,
        default=Path("outputs/e2e_stage1_stage2_5fold_summary.json"),
        help="Where to write aggregated summary JSON",
    )
    args = parser.parse_args()

    per_fold_metrics: Dict[int, Dict[str, float]] = {}
    missing_folds: List[int] = []

    for fold in args.folds:
        path = args.outputs_dir / f"e2e_stage1_stage2_fold{fold}.json"
        if not path.exists():
            missing_folds.append(fold)
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        per_fold_metrics[fold] = flatten_numeric_metrics(data)

    if not per_fold_metrics:
        raise FileNotFoundError(
            f"No fold JSON files found in {args.outputs_dir} for folds {args.folds}."
        )

    if missing_folds:
        print(f"[Warning] Missing fold files for folds: {missing_folds}")

    available_folds = sorted(per_fold_metrics.keys())

    # Collect metric keys present in at least one fold, ordered by appearance
    all_keys: List[str] = []
    seen = set()
    for fold in available_folds:
        for k in per_fold_metrics[fold]:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    # Skip obvious non-metric metadata fields if any exist
    skip_suffixes = {".fold", "fold", ".seed", "seed", ".epochs", "epochs", ".batch_size", "batch_size"}
    metric_keys = [
        k for k in all_keys if k not in skip_suffixes and not any(k.endswith(s) for s in skip_suffixes)
    ]

    summary_records = []
    header_folds = "  ".join(f"Fold {f}" for f in available_folds)
    print(f"\nAggregated over {len(available_folds)} folds: {available_folds}\n")
    print(f"{'Metric':<42} | {header_folds} | {'Mean ± Std'}")
    print("-" * (45 + 8 * len(available_folds) + 24))

    for key in metric_keys:
        vals = [per_fold_metrics[f][key] for f in available_folds if key in per_fold_metrics[f]]
        if not vals:
            continue
        m, s = mean_std(vals)
        fold_cols = "  ".join(
            f"{per_fold_metrics[f][key]:6.4f}" if key in per_fold_metrics[f] else "   N/A"
            for f in available_folds
        )
        print(f"{key:<42} | {fold_cols} | {m:.4f} ± {s:.4f}")
        summary_records.append(
            {
                "metric": key,
                "n_folds": len(vals),
                "per_fold": {
                    str(f): per_fold_metrics[f][key]
                    for f in available_folds
                    if key in per_fold_metrics[f]
                },
                "mean": m,
                "std": s,
            }
        )

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    with args.save_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "folds_included": available_folds,
                "folds_missing": missing_folds,
                "metrics": summary_records,
            },
            f,
            indent=2,
        )
    print(f"\nSaved 5-fold summary JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
