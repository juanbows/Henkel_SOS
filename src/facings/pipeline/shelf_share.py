"""End-to-end share-of-shelf report for one photo: detect -> crop -> brand -> aggregate.

CLI wrapper around facings.recognition.classify_brand's classify_detections /
aggregate_share -- the same functions src/facings/app/api.py uses to serve
this live in the web app. Kept here for offline/one-off use.

Chains the active "producto" detector (runs/detection/active_model.json) with
the brand classifier and its "No producto" filter. Honest accuracy lives in the
blind test, not here: see docs/ronda8.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from facings.detection import model_registry
from facings.detection.inference_service import decode_upload, load_detector, run_inference
from facings.recognition.classify_brand import aggregate_share, classify_detections, drop_duplicates, drop_not_products, load_model, rules_for_classes, transform_for_checkpoint

DEFAULT_BRAND_CHECKPOINT = Path("runs/recognition/brand_r8_v2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--detector-conf", type=float, default=0.25, help="The API's threshold.")
    parser.add_argument("--imgsz", type=int, default=2560, help="The API's inference size; the blind test was graded at it.")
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
    brand_model, classes = load_model(args.brand_checkpoint, device)
    transform = transform_for_checkpoint(args.brand_checkpoint)
    # Same call as the API: a classifier with "No producto" switches the geometric rules off.
    detection = run_inference(detector, image, imgsz=args.imgsz, conf=args.detector_conf,
                              weights_path=detector_weights, **rules_for_classes(classes))
    detections = detection["detections"]
    print(f"Detector: {len(detections)} caja(s) en {args.photo.name}")

    brand_results = drop_not_products(detection, classify_detections(brand_model, classes, transform, image, detections, device))
    brand_results = drop_duplicates(detection, brand_results)
    detections = detection["detections"]
    share = aggregate_share(brand_results, args.min_brand_confidence)

    report = {
        "photo": str(args.photo),
        "total_products_detected": len(detections),
        **share,
        "classifier": str(args.brand_checkpoint),
        "note": "Marca, no SKU exacto. Precisión medida en el test ciego: docs/ronda8.md.",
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
