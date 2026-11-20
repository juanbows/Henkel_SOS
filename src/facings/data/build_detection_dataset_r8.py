"""Build the round 8 detector dataset, cleaned by a model instead of by exception.

Rounds 6 and 7 proved that more photographs labelled by the detector itself move
nothing: the labels teach it what it already believes, mistakes included. Removing the
verified false positives helped, but those were 0.36% of the boxes, so the same kind of
mistake stayed labelled as a product everywhere else.

So every pseudo-label is checked here, not a sample. The brand classifier now has a
"No producto" class and was trained on verified negatives from the same shelves, which
makes it an independent reader of each box: a different architecture looking at the
crop alone, with labels that did not come from the detector. Boxes it rejects become
background. Verified negatives are subtracted by IoU on top of that, and verified
products are protected from the classifier, so human-level labels always win.

The photographs are shrunk to 1600 px, because YOLO resizes to 1280 anyway and decoding
a 12 MP JPEG per sample is what limits training speed here.

Splits come from select_field_photos.py. The temporal test set stays out entirely.
"""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from facings.recognition.classify_brand import crop_box, load_model, transform_for_checkpoint

NOT_PRODUCT = "No producto"
SPLIT_MAP = {"train": "train", "val": "val", "val_new": "val", "test": "test"}
BATCH = 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=Path("runs/reports/detections_round5_clean.parquet"))
    parser.add_argument("--selection", type=Path, default=Path("runs/reports/field_photo_selection.csv"))
    parser.add_argument("--normalized-report", type=Path, default=Path("runs/reports/normalize_registro.csv"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--positive-conf", type=float, default=0.25)
    parser.add_argument("--no-product-threshold", type=float, default=0.5)
    parser.add_argument("--min-box-px", type=float, default=6.0)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--reviewed-boxes", type=Path, default=Path("data/interim/crops/reviewed_boxes.csv"))
    parser.add_argument("--calle80-negatives", type=Path, default=Path("data/interim/crops/calle80_negatives.csv"))
    parser.add_argument("--labels", type=Path, default=Path("data/interim/crops/r8_labels.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/detection_yolo_r8"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_r8.yaml"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/detection_dataset_r8.csv"))
    parser.add_argument("--restart", action="store_true", help="Wipe --output and start over, e.g. with a better classifier.")
    return parser.parse_args()


def split_of_photos(selection: Path, report: Path) -> dict[str, str]:
    chosen = pd.read_csv(selection)
    names = pd.read_csv(report)
    names["file_name"] = names["source_path"].map(lambda p: Path(p).name)
    new = chosen[chosen["is_new"] & (chosen["status"] == "keep")].merge(names, on="file_name")
    splits = {name.replace(".jpg", ""): SPLIT_MAP.get(split) for name, split in zip(new["normalized_name"], new["split"])}
    old = chosen[~chosen["is_new"]]
    splits.update({Path(name).stem: SPLIT_MAP.get(split) for name, split in zip(old["file_name"], old["split"])})
    return {k: v for k, v in splits.items() if v}


def iou_any(box: np.ndarray, others: np.ndarray, threshold: float = 0.5) -> bool:
    if not len(others):
        return False
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) - inter
    return bool((inter / np.clip(area, 1e-9, None) >= threshold).any())


def verified_boxes(args: argparse.Namespace) -> tuple[dict, dict]:
    negative, positive = {}, {}

    def add(store, frame):
        for image_id, group in frame.groupby("image_id"):
            store.setdefault(image_id, []).append(group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float))

    reviewed = pd.read_csv(args.reviewed_boxes)
    is_product = reviewed["is_product"].astype(str) == "True"
    add(negative, reviewed[~is_product])
    add(positive, reviewed[is_product])
    add(negative, pd.read_csv(args.calle80_negatives))
    if args.labels.exists():
        labels = pd.read_csv(args.labels)
        add(negative, labels[labels["label"] == NOT_PRODUCT])
        add(positive, labels[labels["label"] != NOT_PRODUCT])
    return ({k: np.vstack(v) for k, v in negative.items()}, {k: np.vstack(v) for k, v in positive.items()})


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(args.classifier, device)
    transform = transform_for_checkpoint(args.classifier)
    no_product = classes.index(NOT_PRODUCT)

    splits = split_of_photos(args.selection, args.normalized_report)
    detections = pd.read_parquet(args.detections)
    detections = detections[detections["image_id"].isin(splits) & (detections["conf"] >= args.positive_conf)]
    negatives, positives = verified_boxes(args)
    if args.restart:
        shutil.rmtree(args.output, ignore_errors=True)
        args.report.unlink(missing_ok=True)

    # Resumable: the label is the last thing written for a photograph, so a label file on
    # disk means that photograph is finished, and a run cut short loses at most one batch.
    finished = {p.stem for p in args.output.glob("labels/*/*.txt")}
    groups = [item for item in detections.groupby("image_id") if item[0] not in finished]
    print(f"{len(detections)} cajas; {len(finished)} fotos ya hechas, {len(groups)} por hacer", flush=True)

    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    def prepare(item):
        image_id, group = item
        with Image.open(args.photos / f"{image_id}.jpg") as opened:
            photo = opened.convert("RGB")
        width, height = photo.size
        pixel_w = (group["x2"] - group["x1"]) * width
        pixel_h = (group["y2"] - group["y1"]) * height
        group = group[(pixel_w >= args.min_box_px) & (pixel_h >= args.min_box_px)]
        tensors = [transform(crop_box(photo, (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, r.x2 - r.x1, r.y2 - r.y1))
                   for r in group.itertuples()]
        scale = args.max_side / max(width, height)
        small = photo.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS) if scale < 1 else photo
        small.save(args.output / "images" / splits[image_id] / f"{image_id}.jpg", quality=90)
        return image_id, group, tensors

    args.report.parent.mkdir(parents=True, exist_ok=True)
    # Four photographs at a time. A photograph is about 190 crops at 1 MB of tensor each, so
    # 16 at once held 3 GB and pool.map runs ahead of its consumer: alongside a training run
    # that took a 15 GB machine to the OOM killer.
    with ThreadPoolExecutor(max_workers=4) as pool, torch.no_grad():
        for start in range(0, len(groups), 4):
            rows = []
            for image_id, group, tensors in pool.map(prepare, groups[start:start + 4]):
                probabilities = []
                for offset in range(0, len(tensors), BATCH):
                    batch = torch.stack(tensors[offset:offset + BATCH]).to(device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                        probabilities.append(torch.softmax(model(batch), dim=1)[:, no_product].float().cpu().numpy())
                p_no_product = np.concatenate(probabilities) if probabilities else np.zeros(0)

                boxes = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
                negative = negatives.get(image_id, np.zeros((0, 4)))
                positive = positives.get(image_id, np.zeros((0, 4)))
                lines, by_model, by_verified = [], 0, 0
                for box, probability in zip(boxes, p_no_product):
                    if iou_any(box, positive):
                        pass
                    elif iou_any(box, negative):
                        by_verified += 1
                        continue
                    elif probability >= args.no_product_threshold:
                        by_model += 1
                        continue
                    x1, y1, x2, y2 = box
                    lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
                split = splits[image_id]
                (args.output / "labels" / split / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                rows.append({"image_id": image_id, "split": split, "boxes_in": len(boxes), "kept": len(lines),
                             "removed_by_classifier": by_model, "removed_verified": by_verified})
            pd.DataFrame(rows).to_csv(args.report, mode="a", index=False, header=not args.report.exists())
            if start % 320 == 0:
                print(f"{start}/{len(groups)} fotos", flush=True)

    report = pd.read_csv(args.report)
    args.data_config.write_text(yaml.safe_dump({
        "path": str(args.output), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {0: "producto"},
    }, sort_keys=False), encoding="utf-8")
    print(report.groupby("split")[["boxes_in", "kept", "removed_by_classifier", "removed_verified"]].sum().to_string())
    print(report["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
