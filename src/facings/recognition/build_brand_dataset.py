"""Assemble a brand-level classification dataset from Claude's visual crop labels.

Reads data/interim/crops/claude_labels.csv (lote 1) and
claude_labels_batch2.csv (lote 2) -- visual brand labels Claude produced by
looking at crops directly, no human confirmation pass yet (explicitly
skipped per project decision: brand-level accuracy is enough for a first
share-of-shelf pass, exact-SKU accuracy can wait). Only brands with at
least --min-samples labeled crops become a class; everything else is
dropped rather than forced into a class with too little signal.

Output: data/processed/recognition/{train,val}/<brand>/<file>.jpg
Split is group-aware by source image_id (same shelf photo never straddles
train/val), matching build_splits.py's rationale for the detector.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

LOTE1_LABELS = Path("data/interim/crops/claude_labels.csv")
LOTE1_CROPS_DIR = Path("data/interim/crops/pending")
LOTE2_LABELS = Path("data/interim/crops/claude_labels_batch2.csv")
LOTE2_CROPS_DIR = Path("data/interim/crops/nuevos_crops")

BRAND_ALIASES = {
    "PegaStic": "Pega Stic",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-samples", type=int, default=30, help="Minimum labeled crops for a brand to become a class.")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/build_brand_dataset_summary.csv"))
    return parser.parse_args()


def normalize_brand(brand_text) -> str | None:
    if not brand_text or pd.isna(brand_text):
        return None
    brand = brand_text.replace(" (probable)", "").strip()
    if "," in brand:
        return None  # ambiguous multi-brand label, drop rather than guess
    return BRAND_ALIASES.get(brand, brand)


def load_labeled_rows(labels_path: Path, crops_dir: Path) -> list[dict]:
    rows = []
    for row in pd.read_csv(labels_path, dtype=str).to_dict("records"):
        if row.get("is_product") != "True":
            continue
        brand = normalize_brand(row.get("brand_text", ""))
        if brand is None:
            continue
        crop_path = crops_dir / row["filename"]
        if not crop_path.exists():
            continue
        rows.append({"brand": brand, "image_id": row["image_id"], "crop_path": crop_path})
    return rows


def group_split(rows: list[dict], val_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    from sklearn.model_selection import GroupShuffleSplit

    groups = [r["image_id"] for r in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(rows, groups=groups))
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx]


def main() -> None:
    args = parse_args()

    all_rows = load_labeled_rows(LOTE1_LABELS, LOTE1_CROPS_DIR) + load_labeled_rows(LOTE2_LABELS, LOTE2_CROPS_DIR)
    counts = Counter(r["brand"] for r in all_rows)
    kept_brands = {b for b, n in counts.items() if n >= args.min_samples}
    dropped_brands = {b: n for b, n in counts.items() if n < args.min_samples}

    kept_rows = [r for r in all_rows if r["brand"] in kept_brands]

    for split in ("train", "val"):
        for brand in kept_brands:
            (args.output / split / brand).mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = group_split(kept_rows, args.val_size, args.seed)

    report_rows = []
    for split_name, split_rows in (("train", train_rows), ("val", val_rows)):
        for r in split_rows:
            dest = args.output / split_name / r["brand"] / r["crop_path"].name
            shutil.copy2(r["crop_path"], dest)
            report_rows.append({"split": split_name, "brand": r["brand"], "image_id": r["image_id"], "file": r["crop_path"].name})

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(args.report, index=False)

    print(f"Clases incluidas (>= {args.min_samples} muestras):")
    for b in sorted(kept_brands, key=lambda x: -counts[x]):
        n_train = sum(1 for r in train_rows if r["brand"] == b)
        n_val = sum(1 for r in val_rows if r["brand"] == b)
        print(f"  {b}: {counts[b]} total -> {n_train} train / {n_val} val")
    if dropped_brands:
        print(f"\nDescartadas por pocas muestras (< {args.min_samples}): {dropped_brands}")
    print(f"\nDataset -> {args.output}")
    print(f"Reporte -> {args.report}")


if __name__ == "__main__":
    main()
