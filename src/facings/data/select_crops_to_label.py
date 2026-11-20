"""Pick which boxes from the new photographs are worth an annotator's attention.

Labelling boxes at random mostly confirms what the model already knows. Labelling only
the ones it is unsure about teaches it to doubt, and skews the class balance towards
whatever is hard. So the budget is split on purpose:

- uncertain: highest entropy under the current classifier, where a label changes most;
- rare: predicted "Otros" or "No identificado", the classes the blind test shows are
  worst, ranked by confidence so the sure ones get checked too;
- suspect geometry: boxes inference_service's drop rules would remove, about half of
  which are real signage -- the fastest way to collect verified negatives;
- random: an unbiased remainder, so the training set still resembles the real shelf.

At most a few boxes come from each photograph, because what is missing is variety of
stores, days and phones, not more of one shelf.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pillow_heif
import torch
from PIL import Image

from facings.recognition.classify_brand import crop_box, load_model, transform_for_checkpoint

pillow_heif.register_heif_opener()

DROP_ASPECT, DROP_CONF, DROP_CONF_MAX_AREA = 1.4, 0.65, 12000.0
BATCH = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=Path("runs/reports/detections_round5_clean.parquet"))
    parser.add_argument("--selection", type=Path, default=Path("runs/reports/field_photo_selection.csv"))
    parser.add_argument("--normalized-report", type=Path, default=Path("runs/reports/normalize_registro.csv"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--classifier", type=Path, default=Path("runs/recognition/convnext_tiny_sku_embeddings"))
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--per-photo", type=int, default=15, help="Boxes sampled per photograph before ranking.")
    parser.add_argument("--max-per-photo", type=int, default=3, help="Boxes per photograph that can reach an annotator.")
    parser.add_argument("--total", type=int, default=1250)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--scored", type=Path, default=Path("data/interim/crops/r8_scored_boxes.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/crops/r8_to_label.csv"))
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="CSVs of boxes already labelled. Repeatable.")
    parser.add_argument("--only-photos-from", type=str, default=None,
                        help="Raw folder: keep only photographs that came from it (e.g. the latest zip).")
    parser.add_argument("--min-box-px", type=float, default=6.0, help="Smaller boxes teach nothing and cost a label.")
    parser.add_argument("--reuse-scored", action="store_true",
                        help="Pick from an existing --scored file instead of scoring again: no GPU, seconds instead of minutes.")
    return parser.parse_args()


def photos_in_split(selection: Path, report: Path, split: str, source: str | None = None) -> list[str]:
    chosen = pd.read_csv(selection)
    if source:
        chosen = chosen[chosen["path"].str.startswith(source)]
    names = pd.read_csv(report)
    names["file_name"] = names["source_path"].map(lambda p: Path(p).name)
    merged = chosen[(chosen["status"] == "keep") & (chosen["split"] == split)].merge(names, on="file_name")
    return sorted(merged["normalized_name"].str.replace(".jpg", "", regex=False))


def score_boxes(boxes: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(args.classifier, device)
    transform = transform_for_checkpoint(args.classifier)

    def load_photo(item):
        image_id, group = item
        with Image.open(args.photos / f"{image_id}.jpg") as opened:
            photo = opened.convert("RGB")
        return group.index.tolist(), [
            transform(crop_box(photo, (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, r.x2 - r.x1, r.y2 - r.y1))
            for r in group.itertuples()
        ]

    rows = {}
    pending_index, pending_tensors = [], []

    @torch.no_grad()
    def flush():
        if not pending_tensors:
            return
        for start in range(0, len(pending_tensors), BATCH):
            batch = torch.stack(pending_tensors[start:start + BATCH]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                probs = torch.softmax(model(batch), dim=1).float().cpu().numpy()
            for index, row in zip(pending_index[start:start + BATCH], probs):
                rows[index] = row
        pending_index.clear()
        pending_tensors.clear()

    groups = list(boxes.groupby("image_id"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        # Small slices: pool.map runs ahead of its consumer, and each photograph is about
        # 10 MB of tensors, so one big map can fill the RAM before the GPU catches up.
        for start in range(0, len(groups), 16):
            for indices, tensors in pool.map(load_photo, groups[start:start + 16]):
                pending_index.extend(indices)
                pending_tensors.extend(tensors)
            flush()
            if start % 320 == 0:
                print(f"{start} fotos puntuadas", flush=True)

    matrix = np.stack([rows[i] for i in boxes.index])
    out = boxes.copy()
    out["pred"] = [classes[i] for i in matrix.argmax(1)]
    out["pred_conf"] = matrix.max(1)
    out["entropy"] = -(matrix * np.log(matrix + 1e-9)).sum(1)
    return out


def take(pool: pd.DataFrame, n: int, used: set, per_photo: dict, limit: int) -> list[int]:
    picked = []
    for index, row in pool.iterrows():
        if len(picked) >= n:
            break
        if index in used or per_photo.get(row["image_id"], 0) >= limit:
            continue
        used.add(index)
        per_photo[row["image_id"]] = per_photo.get(row["image_id"], 0) + 1
        picked.append(index)
    return picked


def main() -> None:
    args = parse_args()
    labelled = set()
    for path in args.exclude:
        known = pd.read_csv(path)
        labelled |= set(zip(known["image_id"], known["x1"].round(5), known["y1"].round(5)))

    def unlabelled(frame: pd.DataFrame) -> pd.DataFrame:
        if not labelled:
            return frame
        return frame[[key not in labelled for key in zip(frame["image_id"], frame["x1"].round(5), frame["y1"].round(5))]]

    if args.reuse_scored:
        scored = unlabelled(pd.read_parquet(args.scored)).reset_index(drop=True)
        print(f"{len(scored)} cajas sin etiqueta en {args.scored}", flush=True)
        pick(scored, args)
        return

    photos = photos_in_split(args.selection, args.normalized_report, args.split, args.only_photos_from)
    detections = pd.read_parquet(args.detections)
    detections = detections[detections["image_id"].isin(photos) & (detections["conf"] >= 0.25)]
    detections = detections[((detections["x2"] - detections["x1"]) * detections["img_w"] >= args.min_box_px)
                            & ((detections["y2"] - detections["y1"]) * detections["img_h"] >= args.min_box_px)]
    detections = unlabelled(detections)
    sampled = (detections.groupby("image_id", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), args.per_photo), random_state=args.seed), include_groups=True)
               .reset_index(drop=True))
    print(f"{len(sampled)} cajas de {sampled['image_id'].nunique()} fotos", flush=True)

    args.scored.parent.mkdir(parents=True, exist_ok=True)
    scored = score_boxes(sampled, args)
    width = scored["img_w"] * (scored["x2"] - scored["x1"])
    height = scored["img_h"] * (scored["y2"] - scored["y1"])
    scored["suspect_geometry"] = ((width / height.clip(lower=1e-6)) >= DROP_ASPECT) | (
        (scored["conf"] < DROP_CONF) & (width * height < DROP_CONF_MAX_AREA))
    scored.to_parquet(args.scored, index=False)
    pick(scored, args)


def pick(scored: pd.DataFrame, args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    shuffled = scored.iloc[rng.permutation(len(scored))]
    used: set = set()
    per_photo: dict = {}
    limit = args.max_per_photo
    quota = {"uncertain": 0.35, "rare": 0.25, "suspect": 0.20, "random": 0.20}
    picks = {
        "uncertain": take(shuffled.sort_values("entropy", ascending=False), int(args.total * quota["uncertain"]), used, per_photo, limit),
        "rare": take(shuffled[shuffled["pred"].isin(["Otros", "No identificado"])].sort_values("pred_conf", ascending=False),
                     int(args.total * quota["rare"]), used, per_photo, limit),
        "suspect": take(shuffled[shuffled["suspect_geometry"]], int(args.total * quota["suspect"]), used, per_photo, limit),
    }
    picks["random"] = take(shuffled, args.total - sum(len(v) for v in picks.values()), used, per_photo, limit)

    chosen = pd.concat([scored.loc[indices].assign(reason=reason) for reason, indices in picks.items()])
    chosen[["image_id", "x1", "y1", "x2", "y2", "conf", "reason"]].to_csv(args.output, index=False)
    print({k: len(v) for k, v in picks.items()}, f"-> {args.output}")
    print("prediccion del modelo viejo en lo elegido:", chosen["pred"].value_counts().to_dict())


if __name__ == "__main__":
    main()
