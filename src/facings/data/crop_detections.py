"""Cut crops out of detection boxes, for labelling.

Two modes:
  from_predictions: run the trained detector over a folder of real photos and
    crop every box it finds.
  from_annotations: crop from existing YOLO label files against their
    matching images (no detector inference needed).

Either way, these crops are UNLABELED with respect to SKU -- our detector
(and our current YOLO labels) only know "there's a product here", single
class "producto", not which SKU. So output goes to data/interim/crops/pending/
(deliberately not the docs' {train,val,test} shape, since splitting only
makes sense after a human has assigned SKU labels) with a manifest for
review, not straight into a labelled folder: that is for crops someone has
actually looked at. The suggested_* manifest columns are kept empty so the
manifest keeps the schema the crops already in the repo were written with
(they were filled by a FAISS gallery lookup that was removed on 2026-11-20).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

MANIFEST_COLUMNS = [
    "image_id", "box_id", "crop_path", "source_image", "confidence",
    "suggested_sku_id", "suggested_score", "suggested_status",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["from_predictions", "from_annotations"], required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="YOLO label dir, required for --mode from_annotations.")
    parser.add_argument("--weights", type=Path, default=None, help="from_predictions only. Defaults to model_registry.get_active_weights('detector').")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=Path("data/interim/crops/pending"))
    parser.add_argument("--manifest", type=Path, default=None, help="Defaults to <output>/manifest.csv")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def crop_box(image: Image.Image, cx: float, cy: float, w: float, h: float) -> Image.Image:
    W, H = image.size
    x1 = max(0, int((cx - w / 2) * W))
    y1 = max(0, int((cy - h / 2) * H))
    x2 = min(W, int((cx + w / 2) * W))
    y2 = min(H, int((cy + h / 2) * H))
    return image.crop((x1, y1, x2, y2))


def crop_from_predictions(args: argparse.Namespace) -> list[dict]:
    from facings.detection import model_registry
    from facings.detection.inference_service import load_detector, run_inference

    weights_path = args.weights or model_registry.get_active_weights("detector")
    model = load_detector(weights_path)

    rows = []
    for image_path in list_images(args.images):
        image = Image.open(image_path).convert("RGB")
        result = run_inference(model, image, imgsz=args.imgsz, conf=args.conf, augment=args.augment, weights_path=weights_path)
        image_id = image_path.stem
        for det in result["detections"]:
            cx, cy, w, h = det["bbox_normalized_cxcywh"]
            crop = crop_box(image, cx, cy, w, h)
            crop_path = args.output / f"{image_id}__box{det['id']}.jpg"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(crop_path, quality=95)
            rows.append({
                "image_id": image_id, "box_id": det["id"], "crop_path": str(crop_path),
                "source_image": str(image_path), "confidence": det["confidence"],
            })
        print(f"{image_path.name}: {len(result['detections'])} box(es) cropped")
    return rows


def crop_from_annotations(args: argparse.Namespace) -> list[dict]:
    if args.labels is None:
        raise ValueError("--labels is required for --mode from_annotations")

    rows = []
    for image_path in list_images(args.images):
        label_path = args.labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        image_id = image_path.stem
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for box_id, line in enumerate(lines):
            _, cx, cy, w, h = (float(v) if i else int(v) for i, v in enumerate(line.split()))
            crop = crop_box(image, cx, cy, w, h)
            crop_path = args.output / f"{image_id}__box{box_id}.jpg"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(crop_path, quality=95)
            rows.append({
                "image_id": image_id, "box_id": box_id, "crop_path": str(crop_path),
                "source_image": str(image_path), "confidence": "",
            })
        print(f"{image_path.name}: {len(lines)} box(es) cropped")
    return rows


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest or (args.output / "manifest.csv")

    if args.mode == "from_predictions":
        rows = crop_from_predictions(args)
    else:
        rows = crop_from_annotations(args)

    for row in rows:
        row.setdefault("suggested_sku_id", "")
        row.setdefault("suggested_score", "")
        row.setdefault("suggested_status", "")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} crop(s) -> {args.output}")
    print(f"Manifest -> {manifest_path}")
    print(
        "These are UNLABELED pending crops: label them (facings.data.label_with_claude, "
        "or the review app) before training on them."
    )


if __name__ == "__main__":
    main()
