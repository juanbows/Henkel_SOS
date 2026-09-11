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
    # Dos reglas de descarte, validadas sobre 3.315 cajas verificadas emparejadas
    # con su detección. Juntas eliminan el 63,2% de los falsos positivos
    # confirmados y pierden el 4,0% de los productos reales -- 2,1 a 1 a favor.
    #
    # `drop_aspect`: los envases de la categoría son altos y angostos. Lo ancho es
    # cenefa de estante, ficha impresa de bandeja o cartón, y como esa cartelería
    # lleva logo, el clasificador la contaba como una cara de esa marca e inflaba
    # su participación. El umbral es 1,4 y no 1,6 porque las fichas impresas de
    # las bandejas son casi cuadradas: a 1,6 sobrevivían y se contaban como una
    # cara de la marca impresa en ellas. Bajar a 1,4 captura el 73,1% de los
    # falsos positivos confirmados en vez del 59,5%, por 4,2% de los productos
    # en vez de 3,2%.
    #
    # `drop_conf` + `drop_conf_max_area`: los tapones de la fila de atrás asomando
    # sobre el producto de adelante. Son borrosos y de bajo contraste, puntúan por
    # debajo de 0,45, y cada uno sumaba una cara extra. El límite de área no es
    # decorativo: sin él la regla arrasaba el estante superior, donde la foto es
    # más oscura y en ángulo y la confianza mediana cae a 0,40 aunque los packs
    # colgantes sean grandes (31.519 px de mediana, contra 7.164 de un tapón).
    # Quitaba 13 de 19 cajas de esa franja; con el límite quita 3.
    #
    # El umbral es 0,65 y no 0,45: sobre las cajas verificadas elimina el 74,9%
    # de los falsos positivos confirmados en vez del 73,1%, por 5,0% de los
    # productos en vez de 4,2%. Como solo alcanza a cajas por debajo de
    # drop_conf_max_area, lo que se pierde son fragmentos, no caras completas.
    #
    # Una regla por saturación y textura parecía mejor sobre una sola foto y se
    # descartó: sobre el conjunto completo perdía el 29% de los productos.
    drop_aspect: float = 1.4,
    drop_conf: float = 0.65,
    drop_conf_max_area: float = 12000.0,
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
    descartadas = 0
    if r.boxes is not None:
        for box in r.boxes:
            confidence = round(float(box.conf[0]), 4)
            cx, cy, w, h = (round(v, 6) for v in box.xywhn[0].tolist())
            # El aspecto se mide en píxeles, no en coordenadas normalizadas: en una
            # foto 4:3 lo normalizado comprime el ancho y una cenefa no daría el umbral.
            ancha = drop_aspect and h > 0 and (w * image.width) / (h * image.height) >= drop_aspect
            floja = (drop_conf and confidence < drop_conf
                     and (w * image.width) * (h * image.height) < drop_conf_max_area)
            if ancha or floja:
                descartadas += 1
                continue
            confidences.append(confidence)
            detections.append({
                # El id se asigna después del descarte para que sea un índice
                # correlativo de la lista devuelta: los consumidores lo usan así.
                "id": len(detections),
                "class_name": CLASS_NAME,
                "confidence": confidence,
                "bbox_normalized_cxcywh": [cx, cy, w, h],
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
            "inference_params": {
                "imgsz": imgsz, "conf_threshold": conf, "augment_tta": augment,
                "max_det": max_det, "drop_aspect": drop_aspect, "drop_conf": drop_conf,
                "drop_conf_max_area": drop_conf_max_area,
                "filtered_out": descartadas,
            },
        },
        "image": {"width": image.width, "height": image.height},
        "results": {
            "total_products_detected": len(detections),
            "confidence_stats": confidence_stats,
            "known_limitations": KNOWN_LIMITATIONS,
        },
        "detections": detections,
    }
