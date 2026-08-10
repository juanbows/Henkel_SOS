"""Upload a captured gondola photo and its generic 'producto' count to Supabase.

V1 scope (per project decision): only touches capture_sessions, photos, and
facing_counts (with sku_id/brand left NULL, meaning "generic count, no brand
attribution yet"). Does NOT write detections/sku_predictions/model_versions
rows — that per-box, per-brand pipeline is out of scope until the SKU
catalog and recognizer are production-ready (see docs/diseno-recoleccion-datos-supabase.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from facings.db.supabase_client import get_supabase_client

DEFAULT_BUCKET = "gondola-photos"
DEFAULT_EXHIBITION_TYPE = "gondola_regular"
DEFAULT_CATEGORY = "adhesivos_selladores"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--store-name", type=str, required=True)
    parser.add_argument("--exhibition-type", type=str, default=DEFAULT_EXHIBITION_TYPE)
    parser.add_argument("--category", type=str, default=DEFAULT_CATEGORY)
    parser.add_argument("--bucket", type=str, default=DEFAULT_BUCKET)
    parser.add_argument(
        "--detection-result", type=Path, default=None,
        help="JSON produced by predict_yolo-style inference (reads results.total_products_detected)",
    )
    parser.add_argument("--count", type=int, default=None, help="Override/skip --detection-result")
    return parser.parse_args()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slugify(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.strip().upper())


def get_or_create_store(client, store_name: str) -> str:
    store_code = slugify(store_name)[:50]
    existing = client.table("stores").select("id").eq("store_code", store_code).limit(1).execute()
    if existing.data:
        return existing.data[0]["id"]
    inserted = client.table("stores").insert(
        {"store_code": store_code, "store_name": store_name, "status": "active"}
    ).execute()
    return inserted.data[0]["id"]


def ensure_bucket(client, bucket: str) -> None:
    existing = {b.name for b in client.storage.list_buckets()}
    if bucket not in existing:
        client.storage.create_bucket(bucket, options={"public": False})


def main() -> None:
    args = parse_args()
    if not args.photo.exists():
        raise FileNotFoundError(f"Photo not found: {args.photo}")

    count = args.count
    detection_meta: dict = {}
    if count is None and args.detection_result and args.detection_result.exists():
        detection_meta = json.loads(args.detection_result.read_text(encoding="utf-8"))
        count = detection_meta.get("results", {}).get("total_products_detected")
    if count is None:
        raise ValueError("Provide --count or a valid --detection-result JSON with results.total_products_detected")

    client = get_supabase_client(use_service_role=True)
    ensure_bucket(client, args.bucket)
    store_id = get_or_create_store(client, args.store_name)

    now = datetime.now(timezone.utc)
    session_code = f"{slugify(args.store_name)}_{now.strftime('%Y%m%d_%H%M%S')}"
    session = client.table("capture_sessions").insert({
        "session_code": session_code,
        "store_id": store_id,
        "exhibition_type_code": args.exhibition_type,
        "category": args.category,
        "capture_started_at": now.isoformat(),
        "capture_finished_at": now.isoformat(),
    }).execute()
    session_id = session.data[0]["id"]

    with Image.open(args.photo) as img:
        width, height = img.size
    photo_code = f"{session_code}_0001"
    storage_path = f"{slugify(args.store_name)}/{session_code}/{photo_code}{args.photo.suffix.lower()}"

    with args.photo.open("rb") as file:
        client.storage.from_(args.bucket).upload(
            storage_path, file, file_options={"content-type": "image/jpeg"}
        )

    photo_row = client.table("photos").insert({
        "photo_code": photo_code,
        "session_id": session_id,
        "storage_bucket": args.bucket,
        "storage_path": storage_path,
        "original_file_name": args.photo.name,
        "width": width,
        "height": height,
        "sha256": sha256_of(args.photo),
        "captured_at": now.isoformat(),
        "quality_status": "accepted",
    }).execute()
    photo_id = photo_row.data[0]["id"]

    run_code = f"run_{now.strftime('%Y%m%d_%H%M%S')}"
    run = client.table("inference_runs").insert({
        "run_code": run_code,
        "session_id": session_id,
        "status": "completed",
        "started_at": now.isoformat(),
        "finished_at": now.isoformat(),
        "params": detection_meta.get("run_metadata", {"note": "count provided manually via --count"}),
        "notes": "V1 bootstrap: generic 'producto' count only, no brand/SKU attribution yet.",
    }).execute()
    run_id = run.data[0]["id"]

    client.table("facing_counts").insert({
        "inference_run_id": run_id,
        "photo_id": photo_id,
        "store_id": store_id,
        "exhibition_type_code": args.exhibition_type,
        "sku_id": None,
        "brand": None,
        "count": count,
        "uncertain_count": 0,
    }).execute()

    print(f"Store: {args.store_name} ({store_id})")
    print(f"Session: {session_code} ({session_id})")
    print(f"Photo uploaded to: {args.bucket}/{storage_path}")
    print(f"Inference run: {run_code} ({run_id})")
    print(f"Facing count saved: {count} productos")


if __name__ == "__main__":
    main()
