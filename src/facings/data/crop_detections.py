"""Create SKU recognition crops from detection boxes.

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
review, not straight into data/interim/crops/validated/<sku_id>/ the way
build_gallery.py expects -- that folder is for crops a human has actually
confirmed. To help that review go faster, --suggest runs classify_crop.py's
same FAISS gallery lookup against the fresh crops and records a suggested
sku_id + score in the manifest, so a human is correcting guesses instead of
labeling from a blank slate.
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
    parser.add_argument(
        "--suggest", action=argparse.BooleanOptionalAction, default=True,
        help="Run the FAISS gallery lookup on fresh crops and record a suggested SKU in the manifest.",
    )
    parser.add_argument("--gallery-index", type=Path, default=Path("data/processed/gallery/faiss.index"))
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


def add_suggestions(rows: list[dict], output: Path, gallery_index: Path) -> None:
    from facings.recognition.classify_crop import (
        classify_batch, iter_crop_images, load_gallery_lookup, load_index_meta,
        resolve_runtime_config,
    )
    from facings.recognition.embedding_backbone import build_transform, embed_image_paths, load_backbone, resolve_device, validate_image_size

    if not gallery_index.exists():
        print(f"WARNING: no gallery index at {gallery_index} -- skipping suggestions.")
        for row in rows:
            row["suggested_sku_id"], row["suggested_score"], row["suggested_status"] = "", "", "no_index"
        return

    import faiss

    device = resolve_device("auto")
    meta = load_index_meta(gallery_index)
    cfg = resolve_runtime_config(argparse.Namespace(backbone=None, weights=None, image_size=None), meta)
    gallery_lookup = load_gallery_lookup(gallery_index, None)
    index = faiss.read_index(str(gallery_index))

    model = load_backbone(cfg["backbone"], cfg["weights"], device)
    validate_image_size(model, cfg["image_size"])
    transform = build_transform(model, cfg["image_size"])

    crop_paths = [Path(row["crop_path"]) for row in rows]
    embeddings, ok_indices = embed_image_paths(model, transform, crop_paths, device, 32)
    classified = classify_batch(index, gallery_lookup, embeddings, 0.60, 0.40)

    ok_set = set(ok_indices)
    classified_by_index = dict(zip(ok_indices, classified))
    for i, row in enumerate(rows):
        result = classified_by_index.get(i)
        if result is None:
            row["suggested_sku_id"], row["suggested_score"], row["suggested_status"] = "", "", "unreadable"
        else:
            row["suggested_sku_id"] = result["sku_top1"] or ""
            row["suggested_score"] = result["score_top1"] if result["score_top1"] is not None else ""
            row["suggested_status"] = result["status"]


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

    if args.suggest and rows:
        add_suggestions(rows, args.output, args.gallery_index)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} crop(s) -> {args.output}")
    print(f"Manifest -> {manifest_path}")
    print(
        "These are UNLABELED pending crops. Review manifest.csv (suggested_sku_id is a FAISS guess, "
        "not ground truth), then move confirmed ones into data/interim/crops/validated/<sku_id>/ "
        "for build_gallery.py / train_embeddings.py to use."
    )


if __name__ == "__main__":
    main()
