"""Upload a captured gondola photo, its generic 'producto' count, and (if
provided) a brand-level share-of-shelf breakdown to Supabase.

Touches capture_sessions, photos, facing_counts (sku_id still NULL -- no
exact-SKU attribution yet), and share_of_shelf (one row per brand + one per
producer, when brand_share is passed in). Does NOT write detections/
sku_predictions/model_versions rows — that per-box, per-SKU pipeline is out
of scope until the SKU catalog and recognizer are production-ready (see
docs/diseno-recoleccion-datos-supabase.md).

persist_capture() is the shared core used both by this CLI and by the
FastAPI backend (src/facings/app/api.py) — one code path, no duplication.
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


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of(path: Path) -> str:
    return sha256_of_bytes(path.read_bytes())


def slugify(text: str) -> str:
    # str.isalnum() is Unicode-aware and accepts letters like "Ñ" or "É",
    # which Supabase Storage's object-key validation rejects outright
    # ("InvalidKey") -- also require isascii() so only plain A-Z0-9 survive.
    return "".join(c if c.isalnum() and c.isascii() else "_" for c in text.strip().upper())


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


def signed_photo_url(client, bucket: str, storage_path: str, expires_in: int = 3600) -> str | None:
    try:
        result = client.storage.from_(bucket).create_signed_url(storage_path, expires_in)
    except Exception:
        return None
    return result.get("signedUrl") or result.get("signedURL")


def persist_capture(
    client,
    *,
    store_name: str,
    photo_bytes: bytes,
    photo_filename: str,
    width: int,
    height: int,
    count: int,
    detection_run_metadata: dict | None = None,
    exhibition_type: str = DEFAULT_EXHIBITION_TYPE,
    category: str = DEFAULT_CATEGORY,
    bucket: str = DEFAULT_BUCKET,
    now: datetime | None = None,
    brand_share: dict | None = None,
) -> dict:
    """Write one capture (session + photo + inference_run + facing_counts) to Supabase.

    Shared by the CLI (main(), below) and the FastAPI /api/captures endpoint.
    """
    now = now or datetime.now(timezone.utc)

    ensure_bucket(client, bucket)
    store_id = get_or_create_store(client, store_name)

    session_code = f"{slugify(store_name)}_{now.strftime('%Y%m%d_%H%M%S')}"
    session = client.table("capture_sessions").insert({
        "session_code": session_code,
        "store_id": store_id,
        "exhibition_type_code": exhibition_type,
        "category": category,
        "capture_started_at": now.isoformat(),
        "capture_finished_at": now.isoformat(),
    }).execute()
    session_id = session.data[0]["id"]

    photo_code = f"{session_code}_0001"
    suffix = Path(photo_filename).suffix.lower() or ".jpg"
    storage_path = f"{slugify(store_name)}/{session_code}/{photo_code}{suffix}"

    client.storage.from_(bucket).upload(
        storage_path, photo_bytes, file_options={"content-type": "image/jpeg"}
    )

    # photos.sha256 es unico, asi que volver a analizar la misma fotografia
    # rompia la captura con un 502 opaco. Eso es correcto para el pozo de fotos
    # de entrenamiento, donde la unicidad evita contar dos veces la misma imagen,
    # pero no para una captura: reanalizar una foto es una operacion legitima y
    # frecuente -- un ensayo antes de una demostracion, por ejemplo.
    #
    # La fila de photos se reutiliza en vez de duplicarse (el archivo ya esta en
    # Storage) y cada analisis crea su propio inference_run, que es donde vive el
    # resultado. Asi el historial distingue dos analisis de la misma fotografia,
    # que es la informacion util, sin almacenarla dos veces.
    sha = sha256_of_bytes(photo_bytes)
    existing = client.table("photos").select("id").eq("sha256", sha).limit(1).execute()
    if existing.data:
        photo_id = existing.data[0]["id"]
    else:
        photo_row = client.table("photos").insert({
            "photo_code": photo_code,
            "session_id": session_id,
            "storage_bucket": bucket,
            "storage_path": storage_path,
            "original_file_name": photo_filename,
            "width": width,
            "height": height,
            "sha256": sha,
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
        "params": detection_run_metadata or {"note": "count provided manually"},
        "notes": "Generic 'producto' count (facing_counts) + brand-level share of shelf "
                 "(share_of_shelf, bootstrap classifier) -- no exact SKU attribution yet.",
    }).execute()
    run_id = run.data[0]["id"]

    client.table("facing_counts").insert({
        "inference_run_id": run_id,
        "photo_id": photo_id,
        "store_id": store_id,
        "exhibition_type_code": exhibition_type,
        "sku_id": None,
        "brand": None,
        "count": count,
        "uncertain_count": 0,
    }).execute()

    if brand_share:
        share_rows = []
        for level, entities in (("brand", brand_share.get("by_brand", {})), ("producer", brand_share.get("by_producer", {}))):
            for entity_code, d in entities.items():
                share_rows.append({
                    "inference_run_id": run_id,
                    "store_id": store_id,
                    "exhibition_type_code": exhibition_type,
                    "photo_id": photo_id,
                    "aggregation_level": level,
                    "entity_code": entity_code,
                    "total_facings": d["count"],
                    "share_by_count": d["share_pct"] / 100.0,
                })
        if share_rows:
            client.table("share_of_shelf").insert(share_rows).execute()

    return {
        "store_id": store_id,
        "store_name": store_name,
        "session_id": session_id,
        "session_code": session_code,
        "photo_id": photo_id,
        "storage_bucket": bucket,
        "storage_path": storage_path,
        "run_id": run_id,
        "run_code": run_code,
        "count": count,
        "captured_at": now.isoformat(),
    }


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

    with Image.open(args.photo) as img:
        width, height = img.size

    client = get_supabase_client(use_service_role=True)
    result = persist_capture(
        client,
        store_name=args.store_name,
        photo_bytes=args.photo.read_bytes(),
        photo_filename=args.photo.name,
        width=width,
        height=height,
        count=count,
        detection_run_metadata=detection_meta.get("run_metadata"),
        exhibition_type=args.exhibition_type,
        category=args.category,
        bucket=args.bucket,
    )

    print(f"Store: {result['store_name']} ({result['store_id']})")
    print(f"Session: {result['session_code']} ({result['session_id']})")
    print(f"Photo uploaded to: {result['storage_bucket']}/{result['storage_path']}")
    print(f"Inference run: {result['run_code']} ({result['run_id']})")
    print(f"Facing count saved: {result['count']} productos")


if __name__ == "__main__":
    main()
