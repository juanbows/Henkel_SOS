"""Grade the whole pipeline on photographs no model has seen, against blind labels.

Per box: every kept box is scored against its own label. That compares classifiers on
the same boxes well, and it cannot see duplicates -- a box on the cap of a tube already
counted carries the tube's label and scores as a hit. To compare detectors, or to quote
what the system gets right, use evaluate_blind_products.py, which counts physical products.

The numbers this project has been quoting all have a problem. mAP is scored against
the model's own pseudo-labels. The 85.6% brand accuracy is scored against a validation
set holding mislabelled crops and photographs that sit next to training shots of the
same gondola. This set is built differently: eight photographs taken after every
training photograph, from eight phones, chosen before any result existed, with every
box labelled without seeing a prediction.

It also measures what the report actually sells. Box accuracy is a means; the deliverable
is each brand's share of the shelf, so the headline is how far the predicted share lands
from the labelled share, per photograph.

Limits, stated so nobody has to discover them. Labels are Claude's, not a person's:
blind, but one labeller. Boxes come from the pool the detectors proposed, so a product no
detector proposed is invisible here -- this measures precision, not absolute recall.
Eight photographs give a share error with a wide interval; the bootstrap below is by
photograph because boxes on one shelf are not independent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from facings.recognition.classify_brand import (
    NOT_PRODUCT,
    NOT_PRODUCT_THRESHOLD,
    classify_images,
    crop_box,
    load_model,
    transform_for_checkpoint,
)

REPORT_BRANDS = ["Henkel", "Afix", "Sika", "Topex", "Otros", "No identificado"]
BOOTSTRAP_ROUNDS = 2000
DROP_ASPECT, DROP_CONF, DROP_CONF_MAX_AREA = 1.4, 0.65, 12000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data/interim/blind_test/labels.csv"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--classifier", type=Path, default=Path("runs/recognition/convnext_tiny_sku_embeddings"))
    parser.add_argument("--no-product-threshold", type=float, default=NOT_PRODUCT_THRESHOLD,
                        help="Drop a box when P(No producto) reaches this, for classifiers that have that class.")
    parser.add_argument("--keep-rules", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply inference_service's aspect and confidence drop rules.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON with the metrics.")
    return parser.parse_args()


def predict(frame: pd.DataFrame, photos: Path, checkpoint: Path) -> pd.DataFrame:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(checkpoint, device)
    transform = transform_for_checkpoint(checkpoint)
    predictions: dict[int, dict] = {}
    for image_id, group in frame.groupby("image_id"):
        with Image.open(photos / f"{image_id}.jpg") as opened:
            photo = opened.convert("RGB")
        crops = [crop_box(photo, (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, r.x2 - r.x1, r.y2 - r.y1)
                 for r in group.itertuples()]
        results = classify_images(model, classes, transform, crops, device)
        predictions.update(zip(group.index, results))
    frame = frame.copy()
    frame["pred"] = [predictions[i]["brand"] for i in frame.index]
    frame["pred_conf"] = [predictions[i]["confidence"] for i in frame.index]
    frame["p_no_product"] = [predictions[i].get("probabilities", {}).get(NOT_PRODUCT, 0.0) for i in frame.index]
    return frame


def apply_rules(frame: pd.DataFrame, photos: Path) -> pd.Series:
    """The same two rules as inference_service.run_inference, on pixel geometry."""
    sizes = {}
    for image_id in frame["image_id"].unique():
        with Image.open(photos / f"{image_id}.jpg") as opened:
            sizes[image_id] = opened.size
    width = frame["image_id"].map(lambda i: sizes[i][0]) * (frame["x2"] - frame["x1"])
    height = frame["image_id"].map(lambda i: sizes[i][1]) * (frame["y2"] - frame["y1"])
    wide = (width / height.clip(lower=1e-6)) >= DROP_ASPECT
    weak = (frame["conf"] < DROP_CONF) & (width * height < DROP_CONF_MAX_AREA)
    return ~(wide | weak)


def shares(labels: pd.Series) -> pd.Series:
    return labels.value_counts(normalize=True).reindex(REPORT_BRANDS, fill_value=0.0) * 100


def box_metrics(kept: pd.DataFrame, everything: pd.DataFrame) -> dict:
    products = everything[everything["label"] != NOT_PRODUCT]
    out = {
        "boxes_kept": int(len(kept)),
        "precision_pct": round(100 * float((kept["label"] != NOT_PRODUCT).mean()), 1),
        "pool_products_kept_pct": round(100 * float((kept["label"] != NOT_PRODUCT).sum()) / len(products), 1),
        "not_products_kept": int((kept["label"] == NOT_PRODUCT).sum()),
        "not_products_total": int((everything["label"] == NOT_PRODUCT).sum()),
    }
    real = kept[kept["label"] != NOT_PRODUCT]
    out["brand_accuracy_pct"] = round(100 * float((real["pred"] == real["label"]).mean()), 1)
    readable = real[real["label"] != "No identificado"]
    out["brand_accuracy_readable_pct"] = round(100 * float((readable["pred"] == readable["label"]).mean()), 1)
    # Of the brand calls the report makes, how many are right. An abstention is not a call.
    called = real[real["pred"] != "No identificado"]
    out["brand_call_precision_pct"] = round(100 * float((called["pred"] == called["label"]).mean()), 1)
    out["abstention_rate_pct"] = round(100 * float((real["pred"] == "No identificado").mean()), 1)
    return out


def share_errors(kept: pd.DataFrame, everything: pd.DataFrame) -> dict:
    """Per photograph: predicted share over kept boxes vs labelled share over real products."""
    rows = []
    for image_id, group in kept.groupby("image_id"):
        truth = shares(everything[(everything["image_id"] == image_id) & (everything["label"] != NOT_PRODUCT)]["label"])
        predicted = shares(group["pred"])
        rows.append({"image_id": image_id, **{b: float(abs(predicted[b] - truth[b])) for b in REPORT_BRANDS}})
    errors = pd.DataFrame(rows).set_index("image_id")
    rng = np.random.default_rng(0)
    mean_each = errors.to_numpy().mean(axis=1)
    samples = rng.choice(mean_each, size=(BOOTSTRAP_ROUNDS, len(mean_each)), replace=True).mean(axis=1)
    henkel = errors["Henkel"].to_numpy()
    henkel_samples = rng.choice(henkel, size=(BOOTSTRAP_ROUNDS, len(henkel)), replace=True).mean(axis=1)
    return {
        "share_mae_points": round(float(mean_each.mean()), 2),
        "share_mae_ci95": [round(float(v), 2) for v in np.percentile(samples, [2.5, 97.5])],
        "henkel_share_mae_points": round(float(henkel.mean()), 2),
        "henkel_share_mae_ci95": [round(float(v), 2) for v in np.percentile(henkel_samples, [2.5, 97.5])],
        "per_brand_mae": {b: round(float(errors[b].mean()), 2) for b in REPORT_BRANDS},
    }


def confusion(real: pd.DataFrame) -> pd.DataFrame:
    classes = sorted(set(real["label"]) | set(real["pred"]))
    return pd.crosstab(real["label"], real["pred"]).reindex(index=classes, columns=classes, fill_value=0)


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.labels)
    frame = predict(frame, args.photos, args.classifier)

    keep = pd.Series(True, index=frame.index)
    if args.keep_rules:
        keep &= apply_rules(frame, args.photos)
    if (frame["p_no_product"] > 0).any():
        keep &= frame["p_no_product"] < args.no_product_threshold
        keep &= frame["pred"] != NOT_PRODUCT
    kept = frame[keep]

    metrics = {**box_metrics(kept, frame), **share_errors(kept, frame), "classifier": str(args.classifier),
               "photos": int(frame["image_id"].nunique()), "boxes_labeled": int(len(frame))}
    print(json.dumps(metrics, indent=1, ensure_ascii=False))
    print(confusion(kept[kept["label"] != NOT_PRODUCT]).to_string())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
