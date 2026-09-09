"""Build the human-review queue for the crop-review app, highest yield first.

Two things make this queue different from just listing every unreviewed crop.

**Order.** On the 3142 already-reviewed boxes, the detector's own confidence is
useless for finding its mistakes (4.7%-7.5% false positives across every
confidence band). Box shape is not: tall narrow boxes -- tubes and cartridges
standing on a shelf -- are 2.8% false positives, while wide ones run 24% to 73%.
So the queue is sorted by width/height descending, and reviewers hit the dense
part of the error distribution first instead of confirming hundreds of obvious
silicone tubes.

**What the reviewer sees.** Not the bare crop: the crop drawn in place inside its
shelf surroundings. A bare 40x60 patch of cardboard edge is ambiguous even to a
human, and 34% of reviewed products had no legible brand at crop resolution.
Position on the shelf and the neighbours resolve both questions. The box is
located by template matching (locate_reviewed_crops.locate_crop), so this needs
no model and no stored coordinates.

Output: review-app/public/items.json plus, with --upload, one context image per
item in the public `review-crops` bucket under queue/<id>.jpg.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from facings.data.locate_reviewed_crops import LABEL_SOURCES, MIN_MATCH_SCORE, locate_crop

# lote prefix -> crops directory, matching the ids the app already uses
CROP_DIRS = {
    "lote1": Path("data/interim/crops/pending"),
    "lote2": Path("data/interim/crops/nuevos_crops"),
}
DEFAULT_PHOTOS = Path("data/interim/normalized_photos")
BUCKET = "review-crops"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument(
        "--min-aspect", type=float, default=0.5,
        help="Keep boxes at least this wide relative to their height. 0.5 keeps the 3024 crops "
        "holding roughly half the remaining false positives, in a fifth of the review effort.",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = no cap")
    parser.add_argument("--context-pad", type=float, default=1.8, help="Context view size as a multiple of the box.")
    parser.add_argument("--staging", type=Path, default=Path("data/interim/crops/review_queue"))
    parser.add_argument("--output", type=Path, default=Path("review-app/public/items.json"))
    parser.add_argument("--upload", action="store_true", help="Push the context images to Supabase Storage.")
    return parser.parse_args()


def already_reviewed() -> set[str]:
    names: set[str] = set()
    for labels_path, _ in LABEL_SOURCES:
        if labels_path.exists():
            df = pd.read_csv(labels_path, dtype=str)
            names |= set(df.loc[df["is_product"].isin(["True", "False"]), "filename"])
    return names


def candidate_crops(min_aspect: float) -> list[dict]:
    """Unreviewed crops wide enough to be worth a human's time, widest first."""
    reviewed = already_reviewed()
    rows = []
    for lote, crops_dir in CROP_DIRS.items():
        for path in sorted(crops_dir.glob("*.jpg")):
            if path.name in reviewed:
                continue
            try:
                w, h = Image.open(path).size
            except OSError:
                continue
            aspect = w / h if h else 0.0
            if aspect < min_aspect:
                continue
            # photo_000193__box6.jpg -> image_id photo_000193, id lote1_photo_000193__box6
            stem = path.stem
            rows.append({
                "id": f"{lote}_{stem}",
                "image_id": stem.split("__")[0],
                "crop_path": path,
                "aspect": round(aspect, 3),
            })
    rows.sort(key=lambda r: -r["aspect"])
    return rows


def render_context(photo: Image.Image, box: tuple[float, float, float, float], pad: float) -> Image.Image:
    """The box drawn in place inside a padded view of its shelf surroundings."""
    W, H = photo.size
    x1, y1, x2, y2 = (box[0] * W, box[1] * H, box[2] * W, box[3] * H)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # Keep the context roughly square so the crop is not stretched in the UI.
    half = max(bw, bh) * pad / 2
    vx1, vy1 = max(0, int(cx - half)), max(0, int(cy - half))
    vx2, vy2 = min(W, int(cx + half)), min(H, int(cy + half))

    view = photo.crop((vx1, vy1, vx2, vy2)).convert("RGB")
    draw = ImageDraw.Draw(view)
    rect = (x1 - vx1, y1 - vy1, x2 - vx1, y2 - vy1)
    # White under red so the outline survives on both dark and bright shelves.
    draw.rectangle(rect, outline=(255, 255, 255), width=5)
    draw.rectangle(rect, outline=(225, 0, 15), width=3)
    view.thumbnail((640, 640), Image.LANCZOS)
    return view


def main() -> None:
    args = parse_args()
    candidates = candidate_crops(args.min_aspect)
    if args.limit:
        candidates = candidates[: args.limit]
    print(f"{len(candidates)} crops candidatos (aspecto >= {args.min_aspect})")

    args.staging.mkdir(parents=True, exist_ok=True)
    items, missing = [], 0
    photo_cache: dict[str, Image.Image] = {}

    for i, c in enumerate(candidates, 1):
        # Rendering is deterministic, so an image already staged is the image this
        # run would produce. Skipping it makes the whole command resumable: an
        # interrupted upload can be restarted without paying for 3000 template
        # matches again.
        staged = args.staging / f"{c['id']}.jpg"
        if staged.exists():
            items.append({"id": c["id"], "aspect": c["aspect"]})
            continue

        photo_path = args.photos / f"{c['image_id']}.jpg"
        if not photo_path.exists():
            missing += 1
            continue
        located = locate_crop(photo_path, c["crop_path"])
        if located is None or located[0] < MIN_MATCH_SCORE:
            missing += 1
            continue

        if c["image_id"] not in photo_cache:
            photo_cache.clear()  # one photo at a time; these are 4000px originals
            photo_cache[c["image_id"]] = Image.open(photo_path).convert("RGB")
        view = render_context(photo_cache[c["image_id"]], located[1], args.context_pad)
        view.save(args.staging / f"{c['id']}.jpg", quality=88)
        items.append({"id": c["id"], "aspect": c["aspect"]})
        if i % 250 == 0:
            print(f"  {i}/{len(candidates)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} items -> {args.output}  ({missing} sin ubicar, omitidos)")

    if args.upload:
        upload(args.staging, [it["id"] for it in items])


def upload(staging: Path, ids: list[str]) -> None:
    from dotenv import load_dotenv
    from supabase import create_client

    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    storage = client.storage.from_(BUCKET)

    # Skip what the bucket already holds, so a resumed run costs only the remainder.
    try:
        present = {obj["name"] for obj in storage.list("queue", {"limit": 100000})}
    except Exception:  # noqa: BLE001 - a failed listing just means uploading everything
        present = set()
    pending = [i for i in ids if f"{i}.jpg" not in present]
    print(f"{len(present)} ya en el bucket, faltan {len(pending)}")

    done = 0
    for i, item_id in enumerate(pending, 1):
        path = staging / f"{item_id}.jpg"
        try:
            storage.upload(
                f"queue/{item_id}.jpg", path.read_bytes(),
                {"content-type": "image/jpeg", "upsert": "true"},
            )
            done += 1
        except Exception as exc:  # noqa: BLE001 - one bad file must not abort 3000 uploads
            print(f"  fallo {item_id}: {exc}")
        if i % 250 == 0:
            print(f"  subidos {i}/{len(pending)}")
    print(f"{done}/{len(pending)} subidas; {len(present) + done}/{len(ids)} en {BUCKET}/queue/")


if __name__ == "__main__":
    main()
