"""Classify crops by brand with a fine-tuned ConvNeXt, and drop boxes that are not products.

Brand level, not SKU: Afix, Henkel, Sika, Topex, Otros, No identificado. Checkpoints
from train_brand_classifier.py also have a "No producto" class; for those,
drop_not_products() removes every box whose P(No producto) reaches the threshold,
which replaced inference_service's two geometric drop rules (see rules_for_classes).

Two checkpoint formats load here, told apart by model_meta.json:
- partial (train_brand_classifier.py, brand_r8_v2 on): stages.3 + head at fp16;
- head-only (the old train_embeddings.py, convnext_tiny_sku_embeddings): the head alone.
In both, the rest of the backbone is stock timm weights, downloaded the first time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms

DEFAULT_CHECKPOINT_DIR = Path("runs/recognition/brand_r8_v2")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
NOT_PRODUCT = "No producto"
# Chosen on the dev set, never on the blind test: 0.3 keeps 95.3% of real products at 96.8%
# precision. With this filter inference_service's geometric drop rules only cost products,
# so callers should turn them off for a checkpoint that has the class. See rules_for_classes.
NOT_PRODUCT_THRESHOLD = 0.3
# Two boxes on one physical product: the round 8 detector puts a box on the whole tube and
# others on its cap or its upper half, which NMS keeps because their IoU is low. On the blind
# test, 833 of its 2,342 kept boxes were such duplicates. Standard thresholds, not tuned on
# the blind test: IoU >= 0.5, or >= 80% of a box inside another. See duplicate_free.
DUPLICATE_IOU = 0.5
DUPLICATE_INSIDE = 0.8

# The classifier now predicts the reporting classes directly (Henkel / Afix /
# Sika / Otros -- see build_brand_dataset.py --level report), so the producer
# rollup is the identity. Afix stays its own bucket ON PURPOSE: folding it into
# Henkel is exactly what this mapping used to do and what the report must not do.
BRAND_TO_PRODUCER = {
    "Henkel": "Henkel", "Afix": "Afix", "Sika": "Sika", "Topex": "Topex", "Otros": "Otros",
    # A facing whose brand the classifier cannot read. It is reported as such
    # instead of being credited to a brand -- see build_brand_dataset.py.
    "No identificado": "No identificado",
    # Legacy 7-class outputs, in case an older checkpoint is loaded.
    "Sista": "Henkel", "Pattex": "Henkel", "Loctite": "Henkel",
    "Soudal": "Otros", "Pega Stic": "Otros",
}


def read_meta(checkpoint_dir: Path) -> dict:
    meta_path = checkpoint_dir / "model_meta.json"
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"backbone": "convnext_tiny", "head_only_checkpoint": True}


def load_model(checkpoint_dir: Path, device: str) -> tuple[torch.nn.Module, list[str]]:
    classes = json.loads((checkpoint_dir / "classes.json").read_text(encoding="utf-8"))
    meta = read_meta(checkpoint_dir)

    # head_only_checkpoint: best.pt only has the trained classification head (a few KB) --
    # the backbone is unmodified stock pretrained weights, loaded fresh via timm (saving the
    # whole model would have been a 107MB checkpoint for ~7K trained params).
    # trained_prefixes: same idea when the last stages were fine-tuned too. Only those travel,
    # stored at half precision, and the rest of the backbone still comes from timm.
    partial = meta.get("trained_prefixes")
    pretrained_backbone = meta["head_only_checkpoint"] or bool(partial)
    model = timm.create_model(meta["backbone"], pretrained=pretrained_backbone, num_classes=len(classes))
    state_dict = torch.load(checkpoint_dir / "best.pt", map_location=device)
    if partial:
        missing = model.load_state_dict({k: v.float() for k, v in state_dict.items()}, strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"checkpoint keys the model does not have: {missing.unexpected_keys[:3]}")
    elif meta["head_only_checkpoint"]:
        model.head.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, classes


class PadToSquare:
    """Letterbox instead of cropping. A tube 2.25 times taller than wide loses about 60% of
    its height to a center crop, and some of what falls off is where the brand is printed."""

    FILL = (124, 116, 104)  # ImageNet mean, what the padding looks like to the normalized input.

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(image, (self.size, self.size), color=self.FILL)


def build_transform(image_size: int = 224, preprocess: str = "center") -> transforms.Compose:
    resize = [PadToSquare(image_size)] if preprocess == "pad" else [
        transforms.Resize(int(image_size * 1.14)), transforms.CenterCrop(image_size)]
    return transforms.Compose([
        *resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def transform_for_checkpoint(checkpoint_dir: Path) -> transforms.Compose:
    """The preprocessing a checkpoint was trained with travels in its metadata."""
    meta = read_meta(checkpoint_dir)
    return build_transform(meta.get("image_size", 224), meta.get("preprocess", "center"))


def crop_box(image: Image.Image, cx: float, cy: float, w: float, h: float) -> Image.Image:
    W, H = image.size
    # At least one pixel: the detector does emit zero-width boxes on the photograph's edge
    # (11 at conf >= 0.25 across 2439 photographs), and an empty crop crashes the transform,
    # which turned that whole upload into a 500.
    x1 = min(W - 1, max(0, int((cx - w / 2) * W)))
    y1 = min(H - 1, max(0, int((cy - h / 2) * H)))
    x2 = max(x1 + 1, min(W, int((cx + w / 2) * W)))
    y2 = max(y1 + 1, min(H, int((cy + h / 2) * H)))
    return image.crop((x1, y1, x2, y2))


@torch.no_grad()
def classify_images(model, classes: list[str], transform, images: list[Image.Image], device: str, batch_size: int = 32) -> list[dict]:
    results = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        tensors = torch.stack([transform(im.convert("RGB")) for im in batch]).to(device)
        logits = model(tensors)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_idx = probs.max(dim=1)
        for p, idx, row in zip(top_probs.tolist(), top_idx.tolist(), probs.tolist()):
            results.append({"brand": classes[idx], "confidence": round(p, 4),
                            "probabilities": {c: round(v, 4) for c, v in zip(classes, row)}})
    return results


def classify_detections(
    model, classes: list[str], transform, image: Image.Image, detections: list[dict], device: str,
) -> list[dict]:
    """Crop each detection's box out of `image` and classify its brand.

    `detections` is the list from inference_service.run_inference() -- each
    needs a "bbox_normalized_cxcywh" key. Returns one {"brand", "confidence"}
    per detection, same order, so callers can zip() them back together.
    """
    if not detections:
        return []
    crops = [crop_box(image, *det["bbox_normalized_cxcywh"]) for det in detections]
    return classify_images(model, classes, transform, crops, device)


def rules_for_classes(classes: list[str]) -> dict:
    """run_inference's drop rules are a stand-in for a classifier that can reject boxes."""
    return {"drop_aspect": 0.0, "drop_conf": 0.0} if NOT_PRODUCT in classes else {}


def _keep_detections(inference: dict, brand_results: list[dict], keep: list[int], counter: str) -> list[dict]:
    """Keep only the boxes in `keep`, in place, and leave the inference consistent."""
    if len(keep) == len(brand_results):
        return brand_results
    params = inference["run_metadata"]["inference_params"]
    params[counter] = params.get(counter, 0) + len(brand_results) - len(keep)
    detections = [inference["detections"][i] for i in keep]
    # Ids stay correlative because consumers use them as list indices.
    for new_id, detection in enumerate(detections):
        detection["id"] = new_id
    inference["detections"] = detections
    confidences = [d["confidence"] for d in detections]
    inference["results"]["total_products_detected"] = len(detections)
    inference["results"]["confidence_stats"] = {
        "min": round(min(confidences), 4) if confidences else None,
        "max": round(max(confidences), 4) if confidences else None,
        "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
    }
    return [brand_results[i] for i in keep]


def drop_not_products(inference: dict, brand_results: list[dict], threshold: float = NOT_PRODUCT_THRESHOLD) -> list[dict]:
    """Take the boxes the classifier calls "No producto" out of an inference, in place.

    Signage, price strips and shelf parts used to be counted as facings of whatever brand
    is printed on them. A checkpoint without that class has no such probability and passes
    through untouched. Returns the brand results for the surviving boxes, same order.
    """
    keep = [i for i, r in enumerate(brand_results)
            if r.get("probabilities", {}).get(NOT_PRODUCT, 0.0) < threshold and r["brand"] != NOT_PRODUCT]
    return _keep_detections(inference, brand_results, keep, "filtered_not_product")


def duplicate_free(boxes_xyxy: np.ndarray, confidences: np.ndarray,
                   iou: float = DUPLICATE_IOU, inside: float = DUPLICATE_INSIDE) -> list[int]:
    """Indices of the boxes to keep: one box per physical product.

    Two passes:
    1. Overlap. Most confident first, a box goes if it has IoU >= `iou` with a kept one.
    2. Nesting. A box with at least `inside` of its area within another is a part of it
       (cap, label, half a tube) and goes, whatever the confidences say: the detector is
       often surer of a cap than of the tube, and keeping the cap draws a box on a label.
       The exception is a box holding two or more full-height boxes side by side: that
       box spans several products, so it is the one that goes and its contents stay.
    """
    if len(boxes_xyxy) == 0:
        return []
    kept: list[int] = []
    for i in np.argsort(-confidences, kind="stable"):
        if kept:
            other = boxes_xyxy[kept]
            box = boxes_xyxy[i]
            w = np.clip(np.minimum(box[2], other[:, 2]) - np.maximum(box[0], other[:, 0]), 0, None)
            h = np.clip(np.minimum(box[3], other[:, 3]) - np.maximum(box[1], other[:, 1]), 0, None)
            inter = w * h
            area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-12)
            area_other = (other[:, 2] - other[:, 0]) * (other[:, 3] - other[:, 1])
            if (inter / np.clip(area + area_other - inter, 1e-12, None) >= iou).any():
                continue
        kept.append(int(i))

    b = boxes_xyxy[kept]
    w = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    area = np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-12, None)
    nested = (w * h) / area[:, None] >= inside          # nested[a, c]: a lies within c
    np.fill_diagonal(nested, False)
    height = b[:, 3] - b[:, 1]
    full_height = height[:, None] >= 0.6 * height[None, :]
    spans_several = (nested & full_height).sum(axis=0) >= 2
    part_of_one = (nested & ~spans_several[None, :]).any(axis=1)
    drop = spans_several | part_of_one
    return sorted(int(kept[k]) for k in np.flatnonzero(~drop))


def drop_duplicates(inference: dict, brand_results: list[dict],
                    iou: float = DUPLICATE_IOU, inside: float = DUPLICATE_INSIDE) -> list[dict]:
    """Leave one box per physical product, in place. Run it after drop_not_products.

    After, not before: a "No producto" box on a cap can outscore the tube it sits on, and
    deduplicating first would keep the cap, then filter it, and lose the product.
    """
    detections = inference["detections"]
    if len(detections) < 2:
        return brand_results
    boxes = np.array([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                      for cx, cy, w, h in (d["bbox_normalized_cxcywh"] for d in detections)])
    confidences = np.array([d["confidence"] for d in detections])
    return _keep_detections(inference, brand_results, duplicate_free(boxes, confidences, iou, inside),
                            "filtered_duplicates")


def aggregate_share(
    brand_results: list[dict], min_confidence: float = 0.0,
) -> dict:
    """Roll up per-detection brand predictions into brand and producer shares."""
    brand_counts: dict[str, int] = {}
    for r in brand_results:
        label = r["brand"] if r["confidence"] >= min_confidence else "sin_clasificar"
        brand_counts[label] = brand_counts.get(label, 0) + 1

    producer_counts: dict[str, int] = {}
    for brand, n in brand_counts.items():
        producer = BRAND_TO_PRODUCER.get(brand, brand)
        producer_counts[producer] = producer_counts.get(producer, 0) + n

    total = sum(brand_counts.values())

    def to_share_dict(counts: dict[str, int]) -> dict[str, dict]:
        ordered = sorted(counts.items(), key=lambda kv: -kv[1])
        if not total:
            return {label: {"count": n, "share_pct": 0.0} for label, n in ordered}

        # Largest remainder, so the shares add up to exactly 100.0. Rounding each
        # class on its own leaves sums like 99.9, and a share-of-shelf report whose
        # percentages do not total 100 reads as broken to whoever receives it.
        exact = {label: 1000 * n / total for label, n in ordered}
        floors = {label: int(value) for label, value in exact.items()}
        leftover = 1000 - sum(floors.values())
        for label in sorted(exact, key=lambda k: -(exact[k] - floors[k]))[:leftover]:
            floors[label] += 1
        return {
            label: {"count": counts[label], "share_pct": round(floors[label] / 10, 1)}
            for label in exact
        }

    return {"by_brand": to_share_dict(brand_counts), "by_producer": to_share_dict(producer_counts)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/inference/brand_predictions.csv"))
    return parser.parse_args()


def main() -> None:
    import pandas as pd

    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    model, classes = load_model(args.checkpoint_dir, device)
    transform = build_transform()

    paths = sorted(p for p in args.crops.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    images = [Image.open(p) for p in paths]
    results = classify_images(model, classes, transform, images, device)

    rows = [{"filename": p.name, **r} for p, r in zip(paths, results)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Classified {len(rows)} crop(s) -> {args.output}")


if __name__ == "__main__":
    main()
