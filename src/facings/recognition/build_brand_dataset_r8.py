"""Assemble the round 8 brand dataset around a validation set that cannot move.

build_brand_dataset.py re-splits every time its rows change, which is how a rebuild
quietly stops being comparable with the previous score. Here the old train and val
folders are inputs, not outputs: every crop in the old val stays in val, so the 85.6%
and whatever comes next are measured on the same crops.

Added on top:
- crops labelled by eye from the new photographs (label_sheets.py), train only;
- verified negatives as a seventh class, "No producto", kept out of training when they
  come from a photograph in the old val or test splits so they can grade the class;
- mined crops, when given, as CSV with image_id,x1,y1,x2,y2,label;
- a dev folder labelled blind, because a noisy validation set picks the wrong epoch.

Files are cut once into data/interim/crops/r8/ and linked from there.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

from facings.recognition.classify_brand import crop_box

NOT_PRODUCT = "No producto"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/recognition_r8"))
    parser.add_argument("--crops", type=Path, default=Path("data/interim/crops/r8"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--labels", type=Path, action="append", default=[], help="Repeatable CSV of labelled boxes.")
    parser.add_argument("--reviewed-boxes", type=Path, default=Path("data/interim/crops/reviewed_boxes.csv"))
    parser.add_argument("--calle80-negatives", type=Path, default=Path("data/interim/crops/calle80_negatives.csv"))
    parser.add_argument("--legacy-splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--blind-photos", type=Path, default=Path("data/interim/blind_test/blind_photos.csv"))
    parser.add_argument("--relabel", type=Path, default=None,
                        help="CSV (file, mine) of old train crops re-read by eye; val is never touched.")
    parser.add_argument("--dev-labels", type=Path, default=None,
                        help="Boxes labelled blind from val_new photographs: the set epochs are selected on.")
    parser.add_argument("--report", type=Path, default=Path("runs/reports/build_brand_dataset_r8.csv"))
    return parser.parse_args()


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        os.symlink(source.resolve(), destination)


def cut_crops(boxes: pd.DataFrame, photos: Path, crops_dir: Path, prefix: str) -> list[Path]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for image_id, group in boxes.groupby("image_id"):
        photo_path = photos / f"{image_id}.jpg"
        if not photo_path.exists():
            continue
        with Image.open(photo_path) as opened:
            photo = opened.convert("RGB")
        for row in group.itertuples():
            path = crops_dir / f"{prefix}_{image_id}_{row.x1:.5f}_{row.y1:.5f}.jpg"
            if not path.exists():
                crop_box(photo, (row.x1 + row.x2) / 2, (row.y1 + row.y2) / 2, row.x2 - row.x1, row.y2 - row.y1).save(path, quality=95)
            paths[row.Index] = path
    return [paths.get(i) for i in boxes.index]


def main() -> None:
    args = parse_args()
    if args.output.exists():
        shutil.rmtree(args.output)

    relabel: dict[str, str] = {}
    if args.relabel and args.relabel.exists():
        relabel = dict(zip(*(pd.read_csv(args.relabel)[c] for c in ("file", "mine"))))

    rows = []
    for split in ("train", "val"):
        for folder in sorted((args.old / split).iterdir()):
            for file in sorted(folder.iterdir()):
                target = relabel.get(file.name, folder.name) if split == "train" else folder.name
                link(file, args.output / split / target / file.name)
                rows.append({"split": split, "class": target, "file": file.name,
                             "source": "relabeled" if target != folder.name else "old"})

    held_out = set()
    for split in ("val", "test"):
        path = args.legacy_splits / f"{split}.txt"
        if path.exists():
            held_out |= {Path(line).stem for line in path.read_text(encoding="utf-8").split()}
    if args.blind_photos.exists():
        blind = set(pd.read_csv(args.blind_photos)["image_id"])
    else:
        blind = set()

    # Verified negatives that exist as boxes on the photographs.
    negative_sources = []
    reviewed = pd.read_csv(args.reviewed_boxes)
    negative_sources.append(("reviewed", reviewed[reviewed["is_product"].astype(str) != "True"]))
    negative_sources.append(("calle80", pd.read_csv(args.calle80_negatives)))
    for name, frame in negative_sources:
        frame = frame.reset_index(drop=True)
        for row, path in zip(frame.itertuples(), cut_crops(frame, args.photos, args.crops, name)):
            if path is None:
                continue
            split = "val" if row.image_id in held_out else "train"
            link(path, args.output / split / NOT_PRODUCT / path.name)
            rows.append({"split": split, "class": NOT_PRODUCT, "file": path.name, "source": name})

    for labels_path in args.labels:
        labelled = pd.read_csv(labels_path)
        labelled = labelled[~labelled["image_id"].isin(blind | held_out)].reset_index(drop=True)
        for row, path in zip(labelled.itertuples(), cut_crops(labelled, args.photos, args.crops, labels_path.stem)):
            if path is None:
                continue
            link(path, args.output / "train" / row.label / path.name)
            rows.append({"split": "train", "class": row.label, "file": path.name, "source": labels_path.stem})

    if args.dev_labels:
        dev = pd.read_csv(args.dev_labels).reset_index(drop=True)
        for row, path in zip(dev.itertuples(), cut_crops(dev, args.photos, args.crops, "dev")):
            if path is not None:
                link(path, args.output / "dev" / row.label / path.name)
                rows.append({"split": "dev", "class": row.label, "file": path.name, "source": "dev"})

    report = pd.DataFrame(rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)
    print(pd.crosstab(report["class"], report["split"], margins=True).to_string())
    print(pd.crosstab(report["class"], report["source"]).to_string())


if __name__ == "__main__":
    main()
