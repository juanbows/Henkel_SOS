"""Index field photographs by what the file itself can prove: when, where, how sharp.

Every metadata row so far says `no_match`, so build_splits.py has been falling back
to one group per photograph -- several shots of one gondola can land on both sides
of a split. EXIF has the date, the device and usually the GPS fix, which is enough
to rebuild a real group key without anyone typing a spreadsheet.

The perceptual hash is here because sha256 only catches byte-identical copies. The
same photograph sent through WhatsApp comes back recompressed at 1600 px with a
different hash, and counting it twice is exactly the leakage the groups exist to stop.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".heic", ".heif", ".png"}
EXIF_IFD = 0x8769
GPS_IFD = 0x8825
TAG_MAKE, TAG_MODEL, TAG_DATETIME = 271, 272, 306
TAG_DATETIME_ORIGINAL = 36867
HASH_SIZE = 16
QUALITY_SIDE = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, action="append", required=True, help="Repeatable.")
    parser.add_argument("--output", type=Path, default=Path("runs/reports/field_photo_index.csv"))
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def gps_degrees(values, reference) -> float | None:
    try:
        degrees = float(values[0]) + float(values[1]) / 60 + float(values[2]) / 3600
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None
    return -degrees if str(reference).upper() in {"S", "W"} else degrees


def difference_hash(gray: np.ndarray) -> str:
    small = cv2.resize(gray, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def index_one(path: Path) -> dict:
    row = {"path": str(path), "file_name": path.name, "bytes": path.stat().st_size}
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            sub_ifd = exif.get_ifd(EXIF_IFD)
            gps = exif.get_ifd(GPS_IFD)
            row["make"] = str(exif.get(TAG_MAKE, "")).strip("\x00 ")
            row["model"] = str(exif.get(TAG_MODEL, "")).strip("\x00 ")
            row["exif_datetime"] = str(sub_ifd.get(TAG_DATETIME_ORIGINAL) or exif.get(TAG_DATETIME) or "")
            row["lat"] = gps_degrees(gps.get(2), gps.get(1)) if gps else None
            row["lon"] = gps_degrees(gps.get(4), gps.get(3)) if gps else None
            image = ImageOps.exif_transpose(image).convert("L")
            row["width"], row["height"] = image.size
            image.thumbnail((QUALITY_SIDE, QUALITY_SIDE))
            gray = np.asarray(image)
    except Exception as exc:
        row["error"] = repr(exc)[:200]
        return row
    row["sharpness"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    row["brightness"] = round(float(gray.mean()), 1)
    row["dhash"] = difference_hash(gray)
    return row


def main() -> None:
    args = parse_args()
    paths = sorted(
        path for folder in args.images for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(index_one, paths, chunksize=8))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False)
    errors = frame["error"].notna().sum() if "error" in frame else 0
    print(f"{len(frame)} photographs indexed, {errors} unreadable, written to {args.output}")


if __name__ == "__main__":
    main()
