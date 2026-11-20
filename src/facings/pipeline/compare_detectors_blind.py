"""Compare detectors on the blind photographs, on boxes neither one chose alone.

The blind labels cover the boxes round5_clean proposed. A new detector proposes others,
and scoring it only on the old pool would call each of its discoveries a mistake and
never see what it missed. So this pools: boxes from any detector that match no labelled
box go to a new labelling round (`--write-unlabeled`), and once labelled, recall for
every detector is measured against the union of real products anyone found. That is
relative recall: a product no detector proposed stays invisible, and the docstring of
evaluate_blind_test.py says the same.

Each detector then gets its own label table, which evaluate_blind_test.py can grade.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NOT_PRODUCT = "No producto"
IOU = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, nargs="+", required=True, help="Labelled box CSVs, pooled.")
    parser.add_argument("--detections", type=Path, nargs="+", required=True, help="dump_detections.py parquet, one per detector.")
    parser.add_argument("--names", type=str, nargs="+", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--write-unlabeled", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim/blind_test"))
    return parser.parse_args()


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-9, None)


def corners(frame: pd.DataFrame) -> np.ndarray:
    return frame[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)


def main() -> None:
    args = parse_args()
    pool = pd.concat([pd.read_csv(p) for p in args.labels], ignore_index=True)
    photos = sorted(pool["image_id"].unique())

    unlabeled, tables = [], {}
    for name, path in zip(args.names, args.detections):
        boxes = pd.read_parquet(path)
        boxes = boxes[(boxes["conf"] >= args.conf) & boxes["image_id"].isin(photos)].reset_index(drop=True)
        labels = []
        for image_id, group in boxes.groupby("image_id"):
            known = pool[pool["image_id"] == image_id]
            matches = iou_matrix(corners(group), corners(known))
            for row, overlaps in zip(group.itertuples(), matches):
                if len(overlaps) and overlaps.max() >= IOU:
                    labels.append((row.Index, known.iloc[int(overlaps.argmax())]["label"]))
                else:
                    labels.append((row.Index, None))
                    unlabeled.append({"image_id": image_id, "x1": row.x1, "y1": row.y1, "x2": row.x2, "y2": row.y2,
                                      "conf": row.conf, "detector": name})
        boxes["label"] = pd.Series(dict(labels))
        tables[name] = boxes

    if args.write_unlabeled and unlabeled:
        args.write_unlabeled.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(unlabeled)
        # The same missing box can come from two detectors: label it once.
        kept = []
        for image_id, group in frame.groupby("image_id"):
            chosen = []
            for row in group.sort_values("conf", ascending=False).itertuples():
                box = np.array([[row.x1, row.y1, row.x2, row.y2]])
                if not chosen or iou_matrix(box, np.array(chosen)).max() < IOU:
                    chosen.append([row.x1, row.y1, row.x2, row.y2])
                    kept.append(row.Index)
        frame.loc[kept].to_csv(args.write_unlabeled, index=False)
        print(f"{len(kept)} cajas sin etiqueta -> {args.write_unlabeled}")

    # Union of real products: pooled labels, one entry per physical box.
    products = pool[pool["label"] != NOT_PRODUCT]
    rows = []
    for name, table in tables.items():
        found = total = 0
        for image_id, group in products.groupby("image_id"):
            detected = table[table["image_id"] == image_id]
            overlaps = iou_matrix(corners(group), corners(detected))
            found += int((overlaps.max(axis=1) >= IOU).sum()) if overlaps.size else 0
            total += len(group)
        labelled = table["label"].notna()
        rows.append({
            "detector": name,
            "boxes": len(table),
            "unlabeled": int((~labelled).sum()),
            "precision_pct": round(100 * float((table.loc[labelled, "label"] != NOT_PRODUCT).mean()), 1),
            "relative_recall_pct": round(100 * found / max(total, 1), 1),
        })
        table[labelled].to_csv(args.output_dir / f"labels_{name}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
