"""Sync captured photos from Supabase Storage down to local disk for retraining.

Every photo captured through the live app is already uploaded to the
`gondola-photos` bucket via upload_photos_to_supabase.py/persist_capture(),
but nothing pulls them back down -- this is that missing piece. Dedup is by
photos.sha256 against a local manifest (same pattern as normalize_photos.py's
_hash_manifest.csv): a created_at watermark would be fragile against a
partial/failed sync, and this script only needs to avoid re-downloading bytes
it already fetched -- normalize_photos.py already does its own idempotent
sha256 dedup on whatever lands in its --input, so there's no need for a
second, coupled bookkeeping scheme here.

Writes to a folder SEPARATE from data/raw/photos/ (the manually-dropped-in
folder) to keep provenance clear, and writes a metadata CSV in the shape
build_splits.py already expects (store_id, capture_date) so group-aware
splitting works on synced photos instead of silently falling back to
ungrouped per-image splitting.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import pandas as pd

from facings.db.supabase_client import get_supabase_client

DEFAULT_OUTPUT = Path("data/raw/photos_synced")
DEFAULT_METADATA_OUT = Path("data/raw/metadata/photos_synced.csv")
DEFAULT_BUCKET = "gondola-photos"
MANIFEST_NAME = "_synced_manifest.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bucket", type=str, default=DEFAULT_BUCKET)
    parser.add_argument(
        "--since", type=str, default=None,
        help="Optional created_at floor (ISO date). Pure perf optimization -- correctness comes from "
        "the sha256 manifest, not this.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_OUT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_manifest(output_dir: Path) -> dict[str, dict]:
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path, dtype=str)
    return {row["sha256"]: row.to_dict() for _, row in df.iterrows()}


def save_manifest(output_dir: Path, manifest: dict[str, dict]) -> None:
    manifest_path = output_dir / MANIFEST_NAME
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256", "photo_id", "storage_path", "synced_at"])
        for sha256, row in manifest.items():
            writer.writerow([sha256, row["photo_id"], row["storage_path"], row["synced_at"]])


def fetch_photo_rows(client, since: str | None, limit: int | None) -> list[dict]:
    query = client.table("photos").select(
        "id, photo_code, storage_bucket, storage_path, original_file_name, sha256, captured_at, "
        "capture_sessions(exhibition_type_code, category, stores(store_code, store_name))"
    ).order("created_at")
    if since:
        query = query.gte("created_at", since)
    if limit:
        query = query.limit(limit)
    return query.execute().data


def local_filename(row: dict) -> str:
    suffix = (
        Path(row.get("original_file_name") or "").suffix.lower()
        or Path(row["storage_path"]).suffix.lower()
        or ".jpg"
    )
    return f"{row['photo_code']}{suffix}"


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    client = get_supabase_client(use_service_role=True)
    rows = fetch_photo_rows(client, args.since, args.limit)

    manifest = load_manifest(args.output)
    metadata_rows = []
    downloaded = 0
    skipped = 0

    for row in rows:
        sha256 = row.get("sha256")
        if sha256 and sha256 in manifest:
            skipped += 1
            continue

        filename = local_filename(row)
        if args.dry_run:
            downloaded += 1
            continue

        content = client.storage.from_(row["storage_bucket"]).download(row["storage_path"])
        (args.output / filename).write_bytes(content)

        manifest[sha256] = {
            "photo_id": row["id"], "storage_path": row["storage_path"],
            "synced_at": datetime.now().isoformat(),
        }

        session = row.get("capture_sessions") or {}
        store = session.get("stores") or {}
        capture_date = (row.get("captured_at") or "")[:10]
        metadata_rows.append({
            "photo_id": row["id"], "file_name": filename,
            "store_id": store.get("store_code", ""), "capture_date": capture_date,
            "device": "", "section": session.get("category", ""), "notes": "synced_from_supabase",
        })
        downloaded += 1

    if not args.dry_run:
        save_manifest(args.output, manifest)
        if metadata_rows:
            args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
            new_df = pd.DataFrame(metadata_rows)
            if args.metadata_out.exists():
                existing = pd.read_csv(args.metadata_out, dtype=str)
                new_df = pd.concat([existing, new_df], ignore_index=True)
            new_df.to_csv(args.metadata_out, index=False)

    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}New photos: {downloaded}  Already synced (skipped): {skipped}")
    if not args.dry_run:
        print(f"Output -> {args.output}")
        print(f"Metadata -> {args.metadata_out}")


if __name__ == "__main__":
    main()
