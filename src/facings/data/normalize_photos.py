"""Copy raw gondola photos into a normalized, auditable folder.

Assigns stable sequential names, deduplicates by content hash, optionally
fixes EXIF orientation, and writes a per-photo report joined against the
photos metadata CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import pandas as pd
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
CONVERT_TO_JPG = {".heic", ".heif"}
ORIENTATION_EXIF_TAG = 274
MANIFEST_NAME = "_hash_manifest.csv"

METADATA_COLUMNS = ["photo_id", "file_name", "store_id", "capture_date", "device", "section", "notes"]
REPORT_COLUMNS = [
    "source_path",
    "normalized_name",
    "sha256",
    "status",
    "exif_fix_applied",
    "metadata_status",
    "photo_id",
    "store_id",
    "capture_date",
    "device",
    "section",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/photos"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata/photos.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/normalize_photos_summary.csv"))
    parser.add_argument("--fix-orientation", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def iter_candidate_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(p for p in input_dir.rglob("*") if p.is_file())


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(output_dir: Path) -> dict[str, str]:
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path, dtype=str)
    return dict(zip(df["sha256"], df["normalized_name"]))


def save_manifest(output_dir: Path, manifest: dict[str, str]) -> None:
    manifest_path = output_dir / MANIFEST_NAME
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sha256", "normalized_name"])
        for sha256, normalized_name in manifest.items():
            writer.writerow([sha256, normalized_name])


def next_counter(manifest: dict[str, str]) -> int:
    used = 0
    for name in manifest.values():
        stem = Path(name).stem
        prefix = "photo_"
        if stem.startswith(prefix) and stem[len(prefix):].isdigit():
            used = max(used, int(stem[len(prefix):]))
    return used + 1


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        return pd.DataFrame(columns=METADATA_COLUMNS)
    df = pd.read_csv(metadata_path, dtype=str)
    for column in METADATA_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df


def needs_orientation_fix(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            orientation = image.getexif().get(ORIENTATION_EXIF_TAG)
    except Exception:
        return False
    return orientation is not None and orientation != 1


def normalize_extension(suffix: str) -> str:
    ext = suffix.lower()
    if ext in CONVERT_TO_JPG or ext == ".jpeg":
        return ".jpg"
    return ext


def normalize_one(path: Path, output_dir: Path, assigned_name: str, fix_orientation: bool) -> dict:
    destination = output_dir / assigned_name
    needs_format_conversion = path.suffix.lower() in CONVERT_TO_JPG
    orientation_fix_needed = fix_orientation and needs_orientation_fix(path)

    if needs_format_conversion or orientation_fix_needed:
        with Image.open(path) as image:
            corrected = ImageOps.exif_transpose(image) if orientation_fix_needed else image
            if destination.suffix.lower() in {".jpg", ".jpeg"}:
                corrected = corrected.convert("RGB")
                corrected.save(destination, quality=95)
            else:
                corrected.save(destination)
    else:
        shutil.copy2(path, destination)
    return {"exif_fix_applied": orientation_fix_needed}


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata)
    if not args.metadata.exists():
        print(f"WARNING: metadata file not found at {args.metadata} — proceeding without metadata joins.")
    metadata_by_name = {row["file_name"]: row for _, row in metadata.iterrows() if pd.notna(row.get("file_name"))}

    manifest = load_manifest(args.output)
    counter = next_counter(manifest)

    rows: list[dict] = []
    for path in iter_candidate_files(args.input):
        if path.name == MANIFEST_NAME:
            continue

        row = {column: "" for column in REPORT_COLUMNS}
        row["source_path"] = str(path)

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            row["status"] = "skipped_unsupported_extension"
            rows.append(row)
            continue

        try:
            sha256 = compute_sha256(path)
        except OSError as exc:
            row["status"] = "error_unreadable_image"
            row["notes"] = str(exc)
            rows.append(row)
            continue
        row["sha256"] = sha256

        if sha256 in manifest:
            row["normalized_name"] = manifest[sha256]
            row["status"] = "duplicate_skipped"
        else:
            assigned_name = f"photo_{counter:06d}{normalize_extension(path.suffix)}"
            try:
                result = normalize_one(path, args.output, assigned_name, args.fix_orientation)
            except Exception as exc:
                row["status"] = "error_unreadable_image"
                row["notes"] = str(exc)
                rows.append(row)
                continue
            manifest[sha256] = assigned_name
            counter += 1
            row["normalized_name"] = assigned_name
            row["status"] = "copied"
            row["exif_fix_applied"] = result["exif_fix_applied"]

        metadata_row = metadata_by_name.get(path.name)
        if not args.metadata.exists():
            row["metadata_status"] = "no_metadata_file"
        elif metadata_row is None:
            row["metadata_status"] = "no_match"
        else:
            row["metadata_status"] = "matched"
            for column in ["photo_id", "store_id", "capture_date", "device", "section", "notes"]:
                value = metadata_row.get(column)
                row[column] = "" if pd.isna(value) else value

        rows.append(row)

    save_manifest(args.output, manifest)

    report_df = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    report_df.to_csv(args.report, index=False)

    status_counts = report_df["status"].value_counts().to_dict() if not report_df.empty else {}
    print(f"Processed {len(rows)} file(s) from {args.input}")
    for status, count in status_counts.items():
        print(f"  {status}: {count}")
    print(f"Report written to {args.report}")


if __name__ == "__main__":
    main()
