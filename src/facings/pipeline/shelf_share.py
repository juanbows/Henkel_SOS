"""End-to-end share-of-shelf report for one photo: detect -> crop -> brand -> aggregate.

CLI wrapper around facings.recognition.classify_brand's classify_detections /
aggregate_share -- the same functions src/facings/app/api.py uses to serve
this live in the web app. Kept here for offline/one-off use.

Chains the "producto" detector (single-class presence detection, already
trained and deployed) with the brand classifier from train_embeddings.py
(bootstrap fine-tune, ~76% val accuracy -- see
runs/recognition/convnext_tiny_sku_embeddings/history.json for the real
numbers, this is not a polished production model yet).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from facings.detection import model_registry
from facings.detection.inference_service import decode_upload, load_detector, run_inference
from facings.recognition.classify_brand import aggregate_share, build_transform, classify_detections, load_model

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


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    detector_weights = model_registry.get_active_weights("detector")
    detector = load_detector(detector_weights)
    image = decode_upload(args.photo.read_bytes())
    detection = run_inference(detector, image, conf=args.detector_conf, weights_path=detector_weights)
    detections = detection["detections"]
    print(f"Detector: {len(detections)} producto(s) detectado(s) en {args.photo.name}")

    brand_model, classes = load_model(args.brand_checkpoint, device)
    transform = build_transform()
    brand_results = classify_detections(brand_model, classes, transform, image, detections, device)
    share = aggregate_share(brand_results, args.min_brand_confidence)

    report = {
        "photo": str(args.photo),
        "total_products_detected": len(detections),
        **share,
        "note": "Clasificador de marca bootstrap (ver runs/recognition/convnext_tiny_sku_embeddings/history.json). No es SKU exacto.",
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
