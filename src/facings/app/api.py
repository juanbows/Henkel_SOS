"""FastAPI backend for the Henkel SOS v1 mobile capture flow.

POST /api/captures: receive a photo, run the trained detector (with TTA)
plus the brand classifier, persist the capture (+ share-of-shelf)
to Supabase, return the count + boxes + brand share for the frontend to
draw. GET /api/captures: list past captures for the history screen.

Scope: single-class "producto" detection + brand-level classification
(Afix/Henkel/Sika/Topex/Otros/No identificado, plus "No producto" to drop
boxes that are not a product), NOT exact SKU. Honest numbers come from the
blind test in data/interim/blind_test (8 photographs after 2026-10-20), not
from a validation split: runs/reports/blind_det_round8_2560_v2.json.
"""

from __future__ import annotations

import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from facings.data.upload_photos_to_supabase import (
    DEFAULT_BUCKET,
    DEFAULT_CATEGORY,
    DEFAULT_EXHIBITION_TYPE,
    persist_capture,
    signed_photo_url,
)
from facings.db.supabase_client import get_supabase_client
from facings.detection import model_registry
from facings.detection.inference_service import decode_upload, load_detector, run_inference
from facings.recognition.classify_brand import (
    aggregate_share,
    classify_detections,
    drop_duplicates,
    drop_not_products,
    load_model,
    rules_for_classes,
    transform_for_checkpoint,
)

# El front vive en dos sitios: `npm run dev` en la maquina de la demo, y el
# despliegue de Vercel. El de Vercel tiene que figurar aca o el navegador corta
# la peticion por CORS antes de enviarla -- da igual donde corra esta API, sea en
# localhost o en el Space de HuggingFace (ver docs/despliegue-api-gratis.md).
# CORS_EXTRA_ORIGINS (separados por coma) suma otros origenes sin tocar codigo.
CORS_ORIGINS = [
    "http://localhost:3000",
    "https://henkel-sos.vercel.app",
] + [o.strip() for o in os.environ.get("CORS_EXTRA_ORIGINS", "").split(",") if o.strip()]
BRAND_CHECKPOINT_DIR = Path("runs/recognition/brand_r8_v2")
BRAND_MIN_CONFIDENCE = 0.0  # report the top-1 guess as-is; the frontend shows confidence per box

# Formats browsers can't render in a plain <img src="blob:..."> tag (Chrome/Firefox/Edge have
# no built-in HEIC/HEIF decoder, even though Pillow+pillow-heif reads them fine server-side).
# For these, the response includes a re-encoded JPEG preview so the frontend has something to
# show -- otherwise the <img> silently collapses to 0x0 and the whole photo-frame looks broken.
BROWSER_UNVIEWABLE_EXTENSIONS = {".heic", ".heif"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Resolved once here (not per-request) so app.state stays consistent with
    # what was actually loaded into memory, even if the registry's pointer
    # changes on disk later (promoting a new model requires restarting this
    # process to pick it up).
    app.state.model_weights_path = model_registry.get_active_weights("detector")
    app.state.model_round = model_registry.get_active_round("detector")
    app.state.model = load_detector(app.state.model_weights_path)

    app.state.brand_device = "cuda" if torch.cuda.is_available() else "cpu"
    app.state.brand_model, app.state.brand_classes = load_model(BRAND_CHECKPOINT_DIR, app.state.brand_device)
    app.state.brand_transform = transform_for_checkpoint(BRAND_CHECKPOINT_DIR)
    yield


app = FastAPI(title="Henkel SOS", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/captures")
def create_capture(
    photo: UploadFile,
    store_name: str = Form(...),
    exhibition_type: str = Form(DEFAULT_EXHIBITION_TYPE),
    category: str = Form(DEFAULT_CATEGORY),
) -> dict:
    photo_bytes = photo.file.read()
    if not photo_bytes:
        raise HTTPException(status_code=400, detail="Empty photo upload.")

    try:
        image = decode_upload(photo_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc

    preview_image_base64 = None
    filename = (photo.filename or "").lower()
    if any(filename.endswith(ext) for ext in BROWSER_UNVIEWABLE_EXTENSIONS):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        preview_image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    inference = run_inference(
        app.state.model, image,
        imgsz=2560,  # 1280 (the training imgsz) undercounts on tall/dense multi-shelf photos --
                     # verified +23% detections (115->141 on a real capture) for +0.11s, real gain not noise
        weights_path=app.state.model_weights_path,
        model_round=app.state.model_round,
        **rules_for_classes(app.state.brand_classes),
    )

    # El detector a imgsz 2560 con TTA deja reservados varios GB en la caché de
    # PyTorch que ya no usa. En una GPU de 8 GB eso deja al clasificador sin
    # memoria real y CUDA (bajo WSL) se derrama a memoria del sistema: medido,
    # la clasificación pasa de 6,9 s a 124,1 s sobre la misma foto. Devolver los
    # bloques libres a CUDA antes de clasificar cuesta una reasignación en la
    # siguiente detección y ahorra dos órdenes de magnitud aquí.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    brand_results = classify_detections(
        app.state.brand_model, app.state.brand_classes, app.state.brand_transform,
        image, inference["detections"], app.state.brand_device,
    )
    brand_results = drop_not_products(inference, brand_results)
    brand_results = drop_duplicates(inference, brand_results)
    for det, brand in zip(inference["detections"], brand_results):
        det["brand"] = brand["brand"]
        det["brand_confidence"] = brand["confidence"]
    brand_share = aggregate_share(brand_results, BRAND_MIN_CONFIDENCE)

    client = get_supabase_client(use_service_role=True)
    try:
        capture = persist_capture(
            client,
            store_name=store_name,
            photo_bytes=photo_bytes,
            photo_filename=photo.filename or "capture.jpg",
            width=inference["image"]["width"],
            height=inference["image"]["height"],
            count=inference["results"]["total_products_detected"],
            detection_run_metadata=inference["run_metadata"],
            exhibition_type=exhibition_type,
            category=category,
            bucket=DEFAULT_BUCKET,
            brand_share=brand_share,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not save capture to Supabase: {exc}") from exc

    return {
        "capture": {
            "session_id": capture["session_id"],
            "session_code": capture["session_code"],
            "photo_id": capture["photo_id"],
            "store_id": capture["store_id"],
            "store_name": capture["store_name"],
            "captured_at": capture["captured_at"],
        },
        "run_metadata": inference["run_metadata"],
        "image": inference["image"],
        "results": inference["results"],
        "detections": inference["detections"],
        "brand_share": brand_share,
        "preview_image_base64": preview_image_base64,
    }


@app.get("/api/captures")
def list_captures(limit: int = 20) -> dict:
    client = get_supabase_client(use_service_role=True)
    try:
        response = (
            client.table("capture_sessions")
            .select(
                "id, session_code, capture_started_at, stores(store_name), "
                "photos(storage_bucket, storage_path), inference_runs(facing_counts(count))"
            )
            .order("capture_started_at", desc=True)
            .limit(limit)
            .execute()
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not query Supabase: {exc}") from exc

    captures = []
    for row in response.data:
        photos = row.get("photos") or []
        runs = row.get("inference_runs") or []
        total_count = sum(
            fc["count"] for run in runs for fc in (run.get("facing_counts") or [])
        )

        thumbnail_url = None
        if photos:
            thumbnail_url = signed_photo_url(
                client, photos[0]["storage_bucket"], photos[0]["storage_path"]
            )

        store = row.get("stores") or {}
        captures.append({
            "session_id": row["id"],
            "session_code": row["session_code"],
            "store_name": store.get("store_name", "Tienda desconocida"),
            "captured_at": row["capture_started_at"],
            "total_count": total_count,
            "thumbnail_url": thumbnail_url,
        })

    return {"captures": captures}
