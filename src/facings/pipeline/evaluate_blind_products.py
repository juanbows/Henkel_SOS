"""Grade a detector + classifier on the blind test, counting physical products, not boxes.

evaluate_blind_test.py grades every box against its own label. That cannot see duplicates:
a second box on the same tube carries the tube's label and counts as a correct product, so a
detector that boxes the cap and the half-tube as well looks better, not worse. Round 8's
detector did exactly that (833 of its 2,342 kept boxes), and the per-box grading reported it
as an improvement in recall and in share.

Here the truth is the set of physical products:
- every labelled box from every pool (round5's and round8's extras) is grouped, larger box
  first; a box joins a group when IoU >= 0.5 or >= 80% of its area lies inside the group's
  box;
- a group is a product unless all of its boxes say "No producto".

Each kept box of the system under test is then matched to a product (IoU >= 0.5, or >= 80% of
the box inside it). The first box on a product counts; any further one is a duplicate. The
share of a photograph is computed over the kept boxes, duplicates included, because that is
what the report shows; the true share is over the products.

    python -m facings.pipeline.evaluate_blind_products --detector-labels data/interim/blind_test/labels_round8_2560.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from facings.pipeline.evaluate_blind_test import BOOTSTRAP_ROUNDS, REPORT_BRANDS, apply_rules, predict
from facings.recognition.classify_brand import (
    DUPLICATE_INSIDE,
    DUPLICATE_IOU,
    NOT_PRODUCT,
    NOT_PRODUCT_THRESHOLD,
    duplicate_free,
)

BLIND = Path("data/interim/blind_test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector-labels", type=Path, required=True,
                        help="The detector's boxes with their labels, from compare_detectors_blind.py.")
    parser.add_argument("--pool", type=Path, nargs="+",
                        default=[BLIND / "labels.csv", BLIND / "labels_round8_extra.csv"],
                        help="Every labelled box there is on the blind photographs.")
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--classifier", type=Path, default=Path("runs/recognition/brand_r8_v2"))
    parser.add_argument("--keep-rules", action=argparse.BooleanOptionalAction, default=False,
                        help="The old geometric drop rules, for classifiers without 'No producto'.")
    parser.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply classify_brand.drop_duplicates, as the API does.")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def corners(frame: pd.DataFrame) -> np.ndarray:
    return frame[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)


def overlaps(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU, and the fraction of each box of `a` that lies inside each box of `b`."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-12, None)
    return iou, inter / np.clip(area_a[:, None], 1e-12, None)


def physical_products(pool: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for image_id, group in pool.groupby("image_id"):
        group = group.assign(area=(group.x2 - group.x1) * (group.y2 - group.y1)).sort_values("area", ascending=False)
        boxes, labels = [], []
        for row in group.itertuples():
            box = np.array([[row.x1, row.y1, row.x2, row.y2]])
            if boxes:
                iou, inside = overlaps(box, np.array(boxes))
                _, contains = overlaps(np.array(boxes), box)
                hit = np.flatnonzero((iou[0] >= DUPLICATE_IOU) | (inside[0] >= DUPLICATE_INSIDE) | (contains[:, 0] >= DUPLICATE_INSIDE))
                if len(hit):
                    labels[hit[0]].append(row.label)
                    continue
            boxes.append(box[0])
            labels.append([row.label])
        for box, names in zip(boxes, labels):
            products = [n for n in names if n != NOT_PRODUCT]
            label = names[0] if names[0] != NOT_PRODUCT or not products else products[0]
            rows.append({"image_id": image_id, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "label": label})
    return pd.DataFrame(rows)


def shares(labels: pd.Series) -> pd.Series:
    return labels.value_counts(normalize=True).reindex(REPORT_BRANDS, fill_value=0.0) * 100


def main() -> None:
    args = parse_args()
    truth = physical_products(pd.concat([pd.read_csv(p) for p in args.pool], ignore_index=True))
    real = truth[truth["label"] != NOT_PRODUCT]

    frame = predict(pd.read_csv(args.detector_labels), args.photos, args.classifier)
    if args.keep_rules:
        frame = frame[apply_rules(frame, args.photos)]
    if (frame["p_no_product"] > 0).any():
        frame = frame[(frame["p_no_product"] < NOT_PRODUCT_THRESHOLD) & (frame["pred"] != NOT_PRODUCT)]
    if args.dedup:
        frame = pd.concat([group.iloc[duplicate_free(corners(group), group["conf"].to_numpy())]
                           for _, group in frame.groupby("image_id")])

    found = duplicates = not_products = correct = 0
    errors, henkel = [], []
    for image_id, kept in frame.groupby("image_id"):
        products = real[real["image_id"] == image_id]
        iou, inside = overlaps(corners(kept), corners(products))
        score = np.maximum(iou, np.where(inside >= DUPLICATE_INSIDE, 1.0, 0.0))
        seen: set[int] = set()
        for row, match in zip(kept.itertuples(), score):
            j = int(match.argmax()) if len(products) else -1
            if j < 0 or match[j] < DUPLICATE_IOU:
                not_products += 1
            elif j in seen:
                duplicates += 1
            else:
                seen.add(j)
                correct += int(row.pred == products.iloc[j]["label"])
        found += len(seen)
        gap = (shares(kept["pred"]) - shares(products["label"])).abs()
        errors.append(float(gap.mean()))
        henkel.append(float(gap["Henkel"]))

    rng = np.random.default_rng(0)
    errors_arr, henkel_arr = np.array(errors), np.array(henkel)
    boot = rng.choice(errors_arr, size=(BOOTSTRAP_ROUNDS, len(errors_arr)), replace=True).mean(axis=1)
    boot_h = rng.choice(henkel_arr, size=(BOOTSTRAP_ROUNDS, len(henkel_arr)), replace=True).mean(axis=1)
    metrics = {
        "detector_labels": str(args.detector_labels), "classifier": str(args.classifier),
        "keep_rules": args.keep_rules, "dedup": args.dedup,
        "physical_products": int(len(real)), "boxes_kept": int(len(frame)),
        "products_found": int(found), "duplicates": int(duplicates), "not_products": int(not_products),
        "recall_pct": round(100 * found / len(real), 1),
        "boxes_that_are_a_new_product_pct": round(100 * found / max(len(frame), 1), 1),
        "brand_accuracy_pct": round(100 * correct / max(found, 1), 1),
        "share_mae_points": round(float(errors_arr.mean()), 2),
        "share_mae_ci95": [round(float(v), 2) for v in np.percentile(boot, [2.5, 97.5])],
        "henkel_share_mae_points": round(float(henkel_arr.mean()), 2),
        "henkel_share_mae_ci95": [round(float(v), 2) for v in np.percentile(boot_h, [2.5, 97.5])],
    }
    print(json.dumps(metrics, indent=1, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
