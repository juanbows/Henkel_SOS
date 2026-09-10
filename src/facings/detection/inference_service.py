"""Shared detector-loading and inference logic for the FastAPI backend.

Separate from predict_yolo.py, which is a debug CLI that writes annotated
preview images to disk via Ultralytics' own visualizer and never builds a
JSON response contract. This module is the real shared logic used by the
API: load the model once, run inference on an in-memory image, and return
a JSON-serializable dict matching the established result contract.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

from facings.detection import model_registry

# Last-resort fallback only: used by model_registry.get_active_weights() if
# runs/detection/active_model.json doesn't exist yet (fresh checkout).
DEFAULT_WEIGHTS = model_registry.FALLBACK_WEIGHTS["detector"]
CLASS_NAME = "producto"

KNOWN_LIMITATIONS = [
    "Identifica marca (Sika/Sista/Afix/Topex/Pattex/Soudal/Pega Stic), no SKU exacto todavia",
    "Clasificador de marca bootstrap (~76% de exactitud en validacion) - no es un modelo pulido",
    "Puede incluir falsos positivos sobre material grafico (posters, fotos ilustrativas)",
    "No incluye agrupacion por fila/estante dentro del share-of-shelf",
]


def load_detector(weights_path: Path | None = None) -> YOLO:
    """Load the YOLO model once. Call at app startup, never per-request.

    Resolves the active model via model_registry (runs/detection/active_model.json)
    when weights_path isn't given explicitly, instead of a hardcoded round.
    """
    if weights_path is None:
        weights_path = model_registry.get_active_weights("detector")
    if not weights_path.exists():
        raise FileNotFoundError(f"Detector weights not found at {weights_path}")
    return YOLO(weights_path)


def decode_upload(photo_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(photo_bytes))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def run_inference(
    model: YOLO,
    image: Image.Image,
    *,
    imgsz: int = 1280,
    conf: float = 0.25,
    augment: bool = True,
    # El tope de Ultralytics son 300 cajas, y una góndola de ferretería las pasa:
    # medido, una foto de la calle 80 devolvía 300 truncando en confianza 0.396
    # cuando el umbral real es 0.25, o sea 53 productos reales descartados en
    # silencio. El truncado se hace por confianza, así que lo que se pierde son
    # justamente las caras difíciles.
    max_det: int = 1000,
    weights_path: Path | None = None,
    model_round: str | None = None,
) -> dict:
    if weights_path is None:
        weights_path = model_registry.get_active_weights("detector")
    if model_round is None:
        model_round = model_registry.get_active_round("detector")

    results = model.predict(source=image, imgsz=imgsz, conf=conf, augment=augment,
                            max_det=max_det, save=False, verbose=False)
    r = results[0]

    detections = []
    confidences: list[float] = []
    if r.boxes is not None:
        for i, box in enumerate(r.boxes):
            confidence = round(float(box.conf[0]), 4)
            confidences.append(confidence)
            detections.append({
                "id": i,
                "class_name": CLASS_NAME,
                "confidence": confidence,
                "bbox_normalized_cxcywh": [round(v, 6) for v in box.xywhn[0].tolist()],
            })

    confidence_stats = {
        "min": round(min(confidences), 4) if confidences else None,
        "max": round(max(confidences), 4) if confidences else None,
        "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
    }

    return {
        "run_metadata": {
            "run_at": datetime.now(timezone.utc).isoformat(),
            "model_weights": str(weights_path),
            "model_round": model_round,
            "model_class_scheme": "single-class bootstrap (producto), pseudo-labeled detection",
            "inference_params": {"imgsz": imgsz, "conf_threshold": conf, "augment_tta": augment},
        },
        "image": {"width": image.width, "height": image.height},
        "results": {
            "total_products_detected": len(detections),
            "confidence_stats": confidence_stats,
            "known_limitations": KNOWN_LIMITATIONS,
        },
        "detections": detections,
    }
