"""Label detector boxes by eye, in contact sheets, without seeing what any model said.

`build` cuts each box out of its photograph, shuffles them, and lays them out in
numbered sheets. Showing a model's guess next to a crop would turn the labeller into
a rubber stamp, which is how the existing validation set ended up holding a Sista
tube filed under Sika. So nothing about the prediction reaches the sheet, and the
order is random so neighbouring crops from one shelf do not lean on each other.

Crops are enlarged to fill their cell: at native size half of them are too small to
read, and a label nobody could read says something about the display, not the crop.

`record` takes one letter per crop, in order, and appends to the labels file:

    A Afix  H Henkel (Sista, Pattex, Loctite)  S Sika  T Topex  O Otros
    N No identificado (a product whose brand cannot be read)
    X no es producto (signage, price strips, shelf, cardboard, a cap peeking
      from the row behind, a fragment that shows no container)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

LETTERS = {"A": "Afix", "H": "Henkel", "S": "Sika", "T": "Topex", "O": "Otros",
           "N": "No identificado", "X": "No producto"}
CELL_W, CELL_H = 150, 250
COLUMNS = 10
ROWS = 5
BACKGROUND = (28, 28, 28)
DEFAULT_PHOTOS = Path("data/interim/normalized_photos")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("--boxes", type=Path, required=True, help="CSV with image_id,x1,y1,x2,y2 (normalized).")
    build.add_argument("--output", type=Path, required=True, help="Folder for the sheets and their index.")
    build.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    build.add_argument("--seed", type=int, default=20261106)

    record = sub.add_parser("record")
    record.add_argument("--sheets", type=Path, required=True, help="The folder `build` wrote.")
    record.add_argument("--sheet", type=int, required=True)
    record.add_argument("--letters", type=str, required=True, help="One letter per crop; spaces are ignored.")
    record.add_argument("--labels", type=Path, required=True)
    return parser.parse_args()


def fit_to_cell(crop: Image.Image) -> Image.Image:
    scale = min((CELL_W - 4) / crop.width, (CELL_H - 4) / crop.height)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    return crop.resize(size, Image.Resampling.LANCZOS)


def build(args: argparse.Namespace) -> None:
    boxes = pd.read_csv(args.boxes).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    per_sheet = COLUMNS * ROWS
    boxes["sheet"] = boxes.index // per_sheet
    boxes["position"] = boxes.index % per_sheet
    args.output.mkdir(parents=True, exist_ok=True)

    crops: dict[int, Image.Image] = {}
    for image_id, group in boxes.groupby("image_id"):
        with Image.open(args.photos / f"{image_id}.jpg") as opened:
            photo = opened.convert("RGB")
        for row in group.itertuples():
            box = (int(row.x1 * photo.width), int(row.y1 * photo.height),
                   max(int(row.x2 * photo.width), int(row.x1 * photo.width) + 1),
                   max(int(row.y2 * photo.height), int(row.y1 * photo.height) + 1))
            crops[row.Index] = fit_to_cell(photo.crop(box))

    for sheet, group in boxes.groupby("sheet"):
        rows_needed = (len(group) + COLUMNS - 1) // COLUMNS
        canvas = Image.new("RGB", (COLUMNS * CELL_W, rows_needed * CELL_H), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        for row in group.itertuples():
            x, y = (row.position % COLUMNS) * CELL_W, (row.position // COLUMNS) * CELL_H
            canvas.paste(crops[row.Index], (x + 2, y + 2))
            draw.rectangle((x + 2, y + 2, x + 24, y + 15), fill=(0, 0, 0))
            draw.text((x + 4, y + 3), str(row.position), fill=(255, 255, 0))
        canvas.save(args.output / f"sheet_{sheet:03d}.jpg", quality=88)

    boxes.to_csv(args.output / "index.csv", index=False)
    print(f"{len(boxes)} crops de {boxes['image_id'].nunique()} fotos en {boxes['sheet'].nunique()} hojas -> {args.output}")


def record(args: argparse.Namespace) -> None:
    letters = "".join(args.letters.split()).upper()
    index = pd.read_csv(args.sheets / "index.csv")
    rows = index[index["sheet"] == args.sheet].sort_values("position").copy()
    if len(letters) != len(rows):
        raise ValueError(f"hoja {args.sheet}: {len(rows)} crops pero {len(letters)} letras")
    unknown = sorted(set(letters) - set(LETTERS))
    if unknown:
        raise ValueError(f"letras desconocidas: {unknown}")

    rows["label"] = [LETTERS[letter] for letter in letters]
    rows["sheet_set"] = args.sheets.name
    previous = pd.read_csv(args.labels) if args.labels.exists() else pd.DataFrame()
    if len(previous):
        previous = previous[~((previous["sheet_set"] == args.sheets.name) & (previous["sheet"] == args.sheet))]
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([previous, rows], ignore_index=True).to_csv(args.labels, index=False)
    print(f"hoja {args.sheet}: {pd.Series(list(letters)).value_counts().to_dict()}")


def main() -> None:
    args = parse_args()
    {"build": build, "record": record}[args.command](args)


if __name__ == "__main__":
    main()
