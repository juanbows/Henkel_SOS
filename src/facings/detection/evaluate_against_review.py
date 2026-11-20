"""Grade detector checkpoints against human-verified ground truth.

Not mAP. Every round after the first is trained on pseudo-labels, so the
validation labels are the previous model's own output -- mAP partly measures how
well a model agrees with its teacher, and the teacher scores well on itself by
construction. That is how round 3 appeared to jump to 0.918 while making the same
mistakes.

The crop review is the one label source no model produced: someone looked at each
crop and said product or not-a-product. That someone was Claude, not a person
(docs/ronda8.md, section 3). This measures the two things that matter
against it -- how many verified false positives a checkpoint still fires on, and
how many verified products it still finds -- at the operating point the app
actually uses (imgsz 2560, conf 0.25, TTA), not at the training resolution.

Reference numbers on the 3142 reviewed boxes (180 photos), imgsz 2560, measured
before inference_service had its drop rules:

    round3         161/180 FP (89.4%)   2909 productos (98.2%)
    round5_clean   144/180 FP (80.0%)   2931 productos (99.0%)
    round6_sept    148/180 FP (82.2%)   2928 productos (98.9%)   <- rechazado

With the rules, round5_clean fires on 94/180 (52.2%) and keeps 2794 (94.3%). Since
2026-11-20 the active system is round8_e30 with brand_r8_v2's "No producto" filter
instead of the rules, graded on the blind test (facings.pipeline.evaluate_blind_test):
round8 trained on many of these same 180 photographs, with their verified negatives
taken out of its labels, so this measure would flatter it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from facings.data import locate_reviewed_crops
from facings.data.clean_pseudo_labels import iou, to_corners


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--photos", type=Path, default=locate_reviewed_crops.DEFAULT_PHOTOS)
    parser.add_argument("--reviewed-boxes", type=Path, default=locate_reviewed_crops.DEFAULT_OUTPUT)
    parser.add_argument("--imgsz", type=int, default=2560, help="Default matches api.py's operating point.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--no-augment", action="store_true", help="Disable TTA (the app leaves it on).")
    parser.add_argument(
        "--split", action="append", choices=["train", "val", "test"], default=None,
        help="Restrict to photos in these splits (repeatable). Use --split val --split test to "
        "score only photos the model never trained on -- the honest test when the thing being "
        "measured is whether cleaning some photos' false positives generalizes to other photos.",
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--limit-photos", type=int, default=0, help="0 = every photo with reviewed crops")
    parser.add_argument("--output", type=Path, default=Path("runs/reports/evaluate_against_review.csv"))
    return parser.parse_args()


def score_weights(model, weights: Path, reviewed: pd.DataFrame, image_ids: list[str], args) -> dict:
    from facings.detection.inference_service import run_inference

    by_image = {k: v.to_dict("records") for k, v in reviewed.groupby("image_id")}
    fp_hit = fp_total = prod_hit = prod_total = n_dets = 0

    for image_id in image_ids:
        photo = args.photos / f"{image_id}.jpg"
        if not photo.exists():
            continue
        image = Image.open(photo).convert("RGB")
        dets = run_inference(model, image, imgsz=args.imgsz, conf=args.conf,
                             augment=not args.no_augment, weights_path=weights)["detections"]
        boxes = [to_corners(*d["bbox_normalized_cxcywh"]) for d in dets]
        n_dets += len(boxes)
        for r in by_image.get(image_id, []):
            hit = any(iou((r["x1"], r["y1"], r["x2"], r["y2"]), b) >= args.iou for b in boxes)
            if r["is_product"]:
                prod_total += 1
                prod_hit += hit
            else:
                fp_total += 1
                fp_hit += hit

    return {
        "weights": str(weights),
        "fp_fired": fp_hit, "fp_total": fp_total,
        "fp_rate_pct": round(100 * fp_hit / fp_total, 1) if fp_total else 0.0,
        "products_found": prod_hit, "products_total": prod_total,
        "recall_pct": round(100 * prod_hit / prod_total, 1) if prod_total else 0.0,
        "detections": n_dets,
    }


def main() -> None:
    args = parse_args()
    from facings.detection.inference_service import load_detector

    reviewed = locate_reviewed_crops.load(args.photos, args.reviewed_boxes)
    if args.split:
        keep = set()
        for split in args.split:
            keep |= {Path(line).stem for line in (args.splits_dir / f"{split}.txt").read_text().split()}
        reviewed = reviewed[reviewed["image_id"].isin(keep)]
        print(f"Restringido a splits {'+'.join(args.split)}")
    image_ids = sorted(reviewed["image_id"].unique())
    if args.limit_photos:
        image_ids = image_ids[: args.limit_photos]
    print(f"{len(image_ids)} fotos, {len(reviewed)} cajas verificadas a mano "
          f"({int(reviewed['is_product'].sum())} productos / "
          f"{int((~reviewed['is_product'].astype(bool)).sum())} falsos positivos)\n")

    summary = []
    for weights in args.weights:
        model = load_detector(weights)
        row = score_weights(model, weights, reviewed, image_ids, args)
        summary.append(row)
        print(f"{weights}\n"
              f"  falsos positivos que aún dispara: {row['fp_fired']}/{row['fp_total']} ({row['fp_rate_pct']}%)\n"
              f"  productos reales que conserva:    {row['products_found']}/{row['products_total']} ({row['recall_pct']}%)\n"
              f"  detecciones totales:              {row['detections']}\n")

    df = pd.DataFrame(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
