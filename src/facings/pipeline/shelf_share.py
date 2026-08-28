"""End-to-end share-of-shelf report for one photo: detect -> crop -> brand -> aggregate.

Chains the "producto" detector (single-class presence detection, already
trained and deployed) with the brand classifier from train_embeddings.py
(bootstrap fine-tune, ~68% val accuracy -- see runs/recognition/convnext_tiny_sku_embeddings/history.json
for the real numbers, this is not a polished production model yet).

This answers "what's each brand's share of this shelf", not "which exact
SKU is this" -- that's a deliberate, current scope decision (see
docs/estado-clasificacion-crops-batch2.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from facings.detection import model_registry
from facings.detection.inference_service import decode_upload, load_detector, run_inference
from facings.recognition.classify_brand import build_transform, classify_images, load_model

BRAND_TO_PRODUCER = {
    "Afix": "Henkel", "Sista": "Henkel", "Pattex": "Henkel", "Loctite": "Henkel",
    "Sika": "Sika", "Topex": "Topex", "Soudal": "Soudal", "Pega Stic": "Pega Stic",
}

DEFAULT_BRAND_CHECKPOINT = Path("runs/recognition/convnext_tiny_sku_embeddings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--detector-conf", type=float, default=0.4)
    parser.add_argument("--brand-checkpoint", type=Path, default=DEFAULT_BRAND_CHECKPOINT)
    parser.add_argument("--min-brand-confidence", type=float, default=0.0, help="Below this, count as 'sin_clasificar' instead of forcing a brand guess.")
    parser.add_argument("--output", type=Path, default=Path("runs/inference/shelf_share_report.json"))
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def crop_box(image: Image.Image, cx: float, cy: float, w: float, h: float) -> Image.Image:
    W, H = image.size
    x1 = max(0, int((cx - w / 2) * W))
    y1 = max(0, int((cy - h / 2) * H))
    x2 = min(W, int((cx + w / 2) * W))
    y2 = min(H, int((cy + h / 2) * H))
    return image.crop((x1, y1, x2, y2))


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    detector_weights = model_registry.get_active_weights("detector")
    detector = load_detector(detector_weights)
    image = decode_upload(args.photo.read_bytes())
    detection = run_inference(detector, image, conf=args.detector_conf, weights_path=detector_weights)
    detections = detection["detections"]
    print(f"Detector: {len(detections)} producto(s) detectado(s) en {args.photo.name}")

    crops = [crop_box(image, *det["bbox_normalized_cxcywh"]) for det in detections]

    brand_model, classes = load_model(args.brand_checkpoint, device)
    transform = build_transform()
    brand_results = classify_images(brand_model, classes, transform, crops, device) if crops else []

    counts = Counter()
    for r in brand_results:
        label = r["brand"] if r["confidence"] >= args.min_brand_confidence else "sin_clasificar"
        counts[label] += 1

    producer_counts = Counter()
    for brand, n in counts.items():
        producer = BRAND_TO_PRODUCER.get(brand, brand)
        producer_counts[producer] += n

    total = sum(counts.values())
    report = {
        "photo": str(args.photo),
        "total_products_detected": len(detections),
        "total_classified": total,
        "by_brand": {b: {"count": n, "share_pct": round(100 * n / total, 1) if total else 0.0} for b, n in counts.most_common()},
        "by_producer": {p: {"count": n, "share_pct": round(100 * n / total, 1) if total else 0.0} for p, n in producer_counts.most_common()},
        "note": "Clasificador de marca bootstrap (~68% accuracy en validacion, ver runs/recognition/convnext_tiny_sku_embeddings/history.json). No es SKU exacto.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nParticipacion por marca:")
    for b, d in report["by_brand"].items():
        print(f"  {b}: {d['count']} ({d['share_pct']}%)")
    print("\nParticipacion por productor:")
    for p, d in report["by_producer"].items():
        print(f"  {p}: {d['count']} ({d['share_pct']}%)")
    print(f"\nReporte -> {args.output}")


if __name__ == "__main__":
    main()
