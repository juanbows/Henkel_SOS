"""Rank field photographs for a slide: run the real pipeline on each and score the output.

How the presentation photographs of 2026-11-20 were found (docs/presentacion.md):

1. Candidates. Only photographs no model trained on (splits val_new and test_time),
   at full resolution, not recompressed by WhatsApp, sharp and evenly lit.
2. The API's own pipeline on each one, in this process: detector at 2560 with TTA,
   brand classifier, "No producto" filter, duplicate removal.
3. A score for slides, not for accuracy (there is no ground truth on these photos):
   few "No identificado", confident brand calls, little signage removed, large boxes,
   Henkel present and several brands on the shelf, a box count a viewer can take in.

Resumable: photographs already in the stats parquet are skipped.

    python scripts/presentacion/puntuar_fotos.py --output-dir runs/reports/presentacion/seleccion
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from facings.app import api
from facings.detection import model_registry
from facings.detection.inference_service import load_detector, run_inference
from facings.recognition.classify_brand import (
    NOT_PRODUCT,
    classify_detections,
    drop_duplicates,
    drop_not_products,
    load_model,
    rules_for_classes,
    transform_for_checkpoint,
)

BRANDS = ["Henkel", "Afix", "Sika", "Topex", "Otros", "No identificado"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/reports/presentacion/seleccion"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--limit", type=int, default=None, help="Only the first N candidates (for a quick check).")
    return parser.parse_args()


def candidates() -> pd.DataFrame:
    selection = pd.read_csv("runs/reports/field_photo_selection.csv")
    index = pd.read_csv("runs/reports/field_photo_index.csv")
    names = pd.read_csv("runs/reports/normalize_registro.csv")
    names["file_name"] = names["source_path"].map(lambda p: Path(p).name)
    unseen = selection[selection["is_new"] & (selection["status"] == "keep")
                       & selection["split"].isin(["test_time", "val_new"])]
    unseen = unseen.merge(index[["path", "bytes", "brightness"]], on="path").merge(
        names[["file_name", "normalized_name"]], on="file_name")
    keep = unseen[(unseen["side"] >= 4000) & ~unseen["file_name"].str.contains("-WA")
                  & (unseen["bytes"] >= 2_500_000) & (unseen["sharpness"] >= 1800)
                  & unseen["brightness"].between(100, 140)].copy()
    keep["image_id"] = keep["normalized_name"].str.replace(".jpg", "", regex=False)
    return keep[["image_id", "file_name", "split", "capture_date", "model", "side", "sharpness", "brightness", "bytes"]]


def run(cands: pd.DataFrame, photos: Path, stats_path: Path, boxes_path: Path) -> None:
    done = set(pd.read_parquet(stats_path)["image_id"]) if stats_path.exists() else set()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = model_registry.get_active_weights("detector")
    detector = load_detector(weights)
    model, classes = load_model(api.BRAND_CHECKPOINT_DIR, device)
    transform = transform_for_checkpoint(api.BRAND_CHECKPOINT_DIR)
    stats, boxes = [], []

    def flush() -> None:
        for path, rows in ((stats_path, stats), (boxes_path, boxes)):
            frame = pd.DataFrame(rows)
            if path.exists():
                frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
            frame.to_parquet(path, index=False)
            rows.clear()

    for n, image_id in enumerate(cands["image_id"]):
        if image_id in done:
            continue
        start = time.time()
        with Image.open(photos / f"{image_id}.jpg") as opened:
            image = opened.convert("RGB")
        inference = run_inference(detector, image, imgsz=2560, weights_path=weights, model_round="ranking",
                                  **rules_for_classes(classes))
        n_detected = len(inference["detections"])
        if device == "cuda":
            torch.cuda.empty_cache()
        results = drop_not_products(inference, classify_detections(model, classes, transform, image,
                                                                   inference["detections"], device))
        n_after_filter = len(results)
        results = drop_duplicates(inference, results)
        for detection, result in zip(inference["detections"], results):
            cx, cy, w, h = detection["bbox_normalized_cxcywh"]
            boxes.append({"image_id": image_id, "cx": cx, "cy": cy, "w": w, "h": h,
                          "det_conf": detection["confidence"], "brand": result["brand"],
                          "brand_conf": result["confidence"],
                          "p_np": result.get("probabilities", {}).get(NOT_PRODUCT, 0.0)})
        kept = pd.DataFrame([{"brand": r["brand"], "conf": r["confidence"]} for r in results])
        share = kept["brand"].value_counts(normalize=True) if len(kept) else pd.Series(dtype=float)
        stats.append({"image_id": image_id, "n_detected": n_detected,
                      "removed_not_product": n_detected - n_after_filter,
                      "removed_duplicates": n_after_filter - len(kept), "n_kept": len(kept),
                      "mean_brand_conf": float(kept["conf"].mean()) if len(kept) else 0.0,
                      "frac_conf80": float((kept["conf"] >= 0.8).mean()) if len(kept) else 0.0,
                      **{b: float(share.get(b, 0.0)) for b in BRANDS}, "seconds": time.time() - start})
        if len(stats) >= 10:
            flush()
        if n % 20 == 0:
            print(f"{n}/{len(cands)}", flush=True)
    if stats:
        flush()


def rank(cands: pd.DataFrame, stats_path: Path, boxes_path: Path) -> pd.DataFrame:
    stats = pd.read_parquet(stats_path).drop_duplicates("image_id")
    boxes = pd.read_parquet(boxes_path)
    area = boxes.assign(a=boxes["w"] * boxes["h"]).groupby("image_id")["a"].median().rename("box_area")
    frame = stats.merge(cands, on="image_id").merge(area, left_on="image_id", right_index=True)
    frame["frac_not_product"] = frame["removed_not_product"] / frame["n_detected"].clip(lower=1)
    frame["n_brands"] = (frame[["Henkel", "Afix", "Sika", "Topex"]] >= 0.05).sum(axis=1)

    def z(column: pd.Series) -> pd.Series:
        return (column - column.mean()) / column.std()

    frame["score"] = (-1.5 * z(frame["No identificado"]) + z(frame["mean_brand_conf"]) + 0.8 * z(frame["frac_conf80"])
                      - 0.7 * z(frame["frac_not_product"]) + 0.8 * z(np.log(frame["box_area"]))
                      + 1.2 * np.clip(frame["Henkel"] / 0.2, 0, 1) + 0.6 * (frame["n_brands"] >= 3)
                      + 0.4 * (frame["n_brands"] >= 4) - 1.0 * (frame["Henkel"] > 0.75)
                      - 0.8 * (frame["n_kept"] > 300) - 0.8 * (frame["n_kept"] < 50))
    return frame.sort_values("score", ascending=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cands = candidates()
    if args.limit:
        cands = cands.head(args.limit)
    cands.to_csv(args.output_dir / "candidatas.csv", index=False)
    print(f"{len(cands)} candidatas", flush=True)
    stats_path, boxes_path = args.output_dir / "puntajes.parquet", args.output_dir / "cajas.parquet"
    run(cands, args.photos, stats_path, boxes_path)
    ranking = rank(cands, stats_path, boxes_path)
    ranking.to_csv(args.output_dir / "ranking.csv", index=False)
    print(ranking[["image_id", "split", "n_kept", "No identificado", "Henkel", "n_brands", "score"]].head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
