"""Locate every human-reviewed crop back inside its source photo.

The crop review (claude_labels.csv / claude_labels_batch2.csv) says which boxes
are real products and which are cardboard, price tags or instruction cards -- but
it identifies them by `box_id`, an index into the detection list of whatever model
cut the crops. That index is worthless to any other model: box 12 of round3 is not
box 12 of round5. Every consumer of the review needs coordinates, not indices.

crop_detections.py saves each crop as an exact sub-rectangle of the full-resolution
photo (`crop_box(...)`, no padding), so template matching recovers those coordinates
exactly and with no dependency on any model. Over the 180 reviewed false positives
the median correlation peak is 0.984 and the worst is 0.864.

Output: data/interim/crops/reviewed_boxes.csv -- one row per located crop, with
normalized xyxy corners and the human's is_product verdict. Two things read it:
clean_pseudo_labels.py (to delete false positives from the training labels) and
evaluate_against_review.py (to grade a checkpoint against human ground truth).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# (labels csv, directory holding the crop jpgs it refers to)
#
# human_reviews.csv comes last on purpose: it is written by ingest_crop_reviews.py
# from the review team's answers, and where it covers the same box as an earlier
# Claude label the human verdict is the one that survives the dedup in build().
# It appears twice because its rows span both crop directories; a filename only
# exists in one of them, so the wrong pairing simply finds no file.
LABEL_SOURCES = [
    (Path("data/interim/crops/claude_labels.csv"), Path("data/interim/crops/pending")),
    (Path("data/interim/crops/claude_labels_batch2.csv"), Path("data/interim/crops/nuevos_crops")),
    (Path("data/interim/crops/human_reviews.csv"), Path("data/interim/crops/pending")),
    (Path("data/interim/crops/human_reviews.csv"), Path("data/interim/crops/nuevos_crops")),
]
DEFAULT_OUTPUT = Path("data/interim/crops/reviewed_boxes.csv")
DEFAULT_PHOTOS = Path("data/interim/normalized_photos")

# Veredictos que ya vienen con coordenadas exactas y no necesitan localizarse: se
# anotaron sobre las cajas que devolvió el detector, no sobre recortes sueltos.
# Template matching sobre ellos sería reconstruir un dato que ya es exacto.
DIRECT_BOX_SOURCES = [Path("data/interim/crops/calle80_negatives.csv")]

# Below this normalized-correlation peak the crop was not confidently located.
# Consumers drop those rows rather than act on a guessed position.
MIN_MATCH_SCORE = 0.6
# Template matching runs on a downscaled copy: exact enough for IoU>=0.5 matching
# and orders of magnitude cheaper than correlating full 4000px photos.
MATCH_MAX_SIDE = 1200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_reviewed_crops() -> list[dict]:
    """One row per crop a human gave a product/not-product verdict on."""
    rows = []
    for labels_path, crops_dir in LABEL_SOURCES:
        if not labels_path.exists():
            continue
        for row in pd.read_csv(labels_path, dtype=str).to_dict("records"):
            verdict = row.get("is_product")
            if verdict not in ("True", "False"):
                continue
            crop_path = crops_dir / row["filename"]
            if crop_path.exists():
                rows.append({
                    "image_id": row["image_id"],
                    "box_id": int(row["box_id"]),
                    "is_product": verdict == "True",
                    "crop_path": crop_path,
                })
    return rows


def locate_crop(photo_path: Path, crop_path: Path) -> tuple[float, tuple[float, float, float, float]] | None:
    """Find `crop` inside `photo`; return (score, normalized xyxy) or None."""
    import cv2

    photo = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE)
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if photo is None or crop is None:
        return None

    H, W = photo.shape
    ch, cw = crop.shape
    scale = min(1.0, MATCH_MAX_SIDE / max(H, W))
    if scale < 1.0:
        photo_s = cv2.resize(photo, (max(1, int(W * scale)), max(1, int(H * scale))), interpolation=cv2.INTER_AREA)
        crop_s = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
    else:
        photo_s, crop_s = photo, crop

    # A template must fit inside the image it is searched in; a crop only a few
    # pixels wide also carries too little texture to localize. Both give up here.
    if crop_s.shape[0] < 4 or crop_s.shape[1] < 4 or crop_s.shape[0] > photo_s.shape[0] or crop_s.shape[1] > photo_s.shape[1]:
        return None

    result = cv2.matchTemplate(photo_s, crop_s, cv2.TM_CCOEFF_NORMED)
    _, score, _, max_loc = cv2.minMaxLoc(result)
    x, y = max_loc[0] / photo_s.shape[1], max_loc[1] / photo_s.shape[0]
    return float(score), (x, y, x + cw / W, y + ch / H)


def build(photos_dir: Path, output: Path) -> pd.DataFrame:
    crops = load_reviewed_crops()
    print(f"Localizando {len(crops)} crops revisados...")

    rows = []
    for i, c in enumerate(crops, 1):
        photo_path = photos_dir / f"{c['image_id']}.jpg"
        located = locate_crop(photo_path, c["crop_path"]) if photo_path.exists() else None
        if located is None:
            continue
        score, (x1, y1, x2, y2) = located
        rows.append({"image_id": c["image_id"], "box_id": c["box_id"], "is_product": c["is_product"],
                     "score": round(score, 4), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if i % 250 == 0:
            print(f"  {i}/{len(crops)}")

    df = pd.DataFrame(rows)
    df = df[df["score"] >= MIN_MATCH_SCORE]
    # Last verdict wins -- see LABEL_SOURCES on why that means the human one.
    df = df.drop_duplicates(subset=["image_id", "box_id"], keep="last")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"{len(df)} ubicados ({int(df['is_product'].sum())} productos / "
          f"{int((~df['is_product']).sum())} falsos positivos) -> {output}")
    return df


def load_direct_boxes() -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in DIRECT_BOX_SOURCES if p.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load(photos_dir: Path = DEFAULT_PHOTOS, cache: Path = DEFAULT_OUTPUT, rebuild: bool = False) -> pd.DataFrame:
    """Cached accessor used by clean_pseudo_labels.py and evaluate_against_review.py."""
    df = build(photos_dir, cache) if (rebuild or not cache.exists()) else pd.read_csv(cache)
    df = df[df["score"] >= MIN_MATCH_SCORE]
    direct = load_direct_boxes()
    if not direct.empty:
        df = pd.concat([df, direct], ignore_index=True)
    return df.drop_duplicates(subset=["image_id", "box_id"], keep="last")


def main() -> None:
    args = parse_args()
    build(args.photos, args.output)


if __name__ == "__main__":
    main()
