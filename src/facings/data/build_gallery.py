"""Build a validated SKU gallery for embedding search.

Combines packshots and validated crops into data/processed/gallery/, keeping
only images whose SKU is present and active in skus.csv.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

SKU_COLUMNS = ["sku_id", "brand", "line", "product_name", "presentation", "barcode", "status", "notes"]
GALLERY_COLUMNS = ["image_id", "sku_id", "brand", "line", "product_name", "source", "image_path", "sku_status"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packshots", type=Path, default=Path("data/raw/packshots"))
    parser.add_argument("--validated-crops", type=Path, default=Path("data/interim/crops/validated"))
    parser.add_argument("--skus", type=Path, default=Path("data/raw/metadata/skus.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/gallery"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/build_gallery_summary.csv"))
    return parser.parse_args()


def load_skus(skus_path: Path) -> pd.DataFrame:
    if not skus_path.exists():
        return pd.DataFrame(columns=SKU_COLUMNS)
    df = pd.read_csv(skus_path, dtype=str)
    for column in SKU_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df


def iter_sku_folders(root: Path) -> dict[str, list[Path]]:
    if not root.exists():
        return {}
    result: dict[str, list[Path]] = {}
    for sku_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in sku_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            result[sku_dir.name] = images
    return result


def build_gallery_rows(
    skus: pd.DataFrame,
    packshot_images: dict[str, list[Path]],
    crop_images: dict[str, list[Path]],
    output_images_dir: Path,
) -> tuple[list[dict], dict[str, int]]:
    skip_counts = {"unknown_sku": 0, "inactive_sku": 0, "copy_error": 0}
    skus_by_id = {row["sku_id"]: row for _, row in skus.iterrows() if pd.notna(row.get("sku_id"))}

    rows: list[dict] = []
    for source_name, images_by_sku in (("packshot", packshot_images), ("validated_crop", crop_images)):
        for sku_id, images in images_by_sku.items():
            sku_row = skus_by_id.get(sku_id)
            if sku_row is None:
                skip_counts["unknown_sku"] += len(images)
                continue
            status = sku_row.get("status")
            if pd.isna(status) or status != "active":
                skip_counts["inactive_sku"] += len(images)
                continue

            dest_dir = output_images_dir / sku_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            for index, image_path in enumerate(images, start=1):
                dest_name = f"{sku_id}__{source_name}__{index:04d}{image_path.suffix.lower()}"
                dest_path = dest_dir / dest_name
                try:
                    shutil.copy2(image_path, dest_path)
                except OSError:
                    skip_counts["copy_error"] += 1
                    continue
                rows.append(
                    {
                        "image_id": f"{sku_id}__{source_name}__{index:04d}",
                        "sku_id": sku_id,
                        "brand": sku_row.get("brand", ""),
                        "line": sku_row.get("line", ""),
                        "product_name": sku_row.get("product_name", ""),
                        "source": source_name,
                        "image_path": str(dest_path),
                        "sku_status": status,
                    }
                )
    return rows, skip_counts


def main() -> None:
    args = parse_args()
    images_dir = args.output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    skus = load_skus(args.skus)
    if not args.skus.exists() or skus.empty:
        print(f"WARNING: {args.skus} missing or empty — gallery will be empty.", file=sys.stderr)

    packshot_images = iter_sku_folders(args.packshots)
    crop_images = iter_sku_folders(args.validated_crops)
    if not packshot_images and not crop_images:
        print(
            f"WARNING: no packshots found under {args.packshots} and no validated crops under "
            f"{args.validated_crops} — gallery.csv will be written with 0 rows.",
            file=sys.stderr,
        )

    rows, skip_counts = build_gallery_rows(skus, packshot_images, crop_images, images_dir)

    gallery_df = pd.DataFrame(rows, columns=GALLERY_COLUMNS)
    gallery_df.to_csv(args.output / "gallery.csv", index=False)
    pd.DataFrame([skip_counts]).to_csv(args.report, index=False)

    sku_count = gallery_df["sku_id"].nunique() if rows else 0
    print(f"Gallery written: {len(rows)} image(s) across {sku_count} SKU(s).")
    for reason, count in skip_counts.items():
        if count:
            print(f"  skipped ({reason}): {count}")
    print(f"gallery.csv -> {args.output / 'gallery.csv'}")
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
