"""Run a detector once over many photographs and keep every box it found.

Evaluation used to re-run the GPU for each question: which threshold, which filter,
which subset. Here the expensive part happens once, at the low confidence end, and
every rule that only removes boxes -- thresholds, inference_service's drop rules, a
verifier -- becomes a filter over this table that takes milliseconds.

That equivalence needs the threshold to be genuinely low and max_det high enough not
to truncate: Ultralytics applies conf before NMS, and NMS only lets a box be removed
by a higher-scoring one, so what survives at 0.25 does not depend on the boxes below
0.25 being there.

Half precision is what makes this fit next to anything else on the GPU: 2560 with TTA
peaks under 1 GB and takes 0.37 s a photograph. Resumable, because it runs for a while.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pillow_heif
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

pillow_heif.register_heif_opener()

FLUSH_EVERY = 100
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".heic", ".heif", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, action="append", required=True, help="Folder, repeatable.")
    parser.add_argument("--output", type=Path, required=True, help="Parquet file. Existing rows are kept and skipped.")
    parser.add_argument("--imgsz", type=int, default=2560)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--max-det", type=int, default=3000)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="0")
    return parser.parse_args()


def boxes_of(result, image_id: str, width: int, height: int) -> list[dict]:
    rows = []
    if result.boxes is None:
        return rows
    xyxyn = result.boxes.xyxyn.cpu().tolist()
    confidences = result.boxes.conf.cpu().tolist()
    for (x1, y1, x2, y2), confidence in zip(xyxyn, confidences):
        rows.append({"image_id": image_id, "x1": round(x1, 6), "y1": round(y1, 6), "x2": round(x2, 6),
                     "y2": round(y2, 6), "conf": round(confidence, 4), "img_w": width, "img_h": height})
    return rows


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    done = pd.read_parquet(args.output) if args.output.exists() else pd.DataFrame()
    done_ids = set(done["image_id"]) if len(done) else set()
    paths = sorted(p for folder in args.images for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem not in done_ids)
    print(f"{len(done_ids)} ya hechas, {len(paths)} por hacer", flush=True)

    model = YOLO(str(args.weights))
    frames, pending = ([done] if len(done) else []), []

    def flush() -> None:
        if pending:
            frames.append(pd.DataFrame(pending))
            pending.clear()
        pd.concat(frames, ignore_index=True).to_parquet(args.output, index=False)

    for count, path in enumerate(paths, 1):
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        result = model.predict(source=image, imgsz=args.imgsz, conf=args.conf, augment=args.augment,
                               max_det=args.max_det, half=args.half, device=args.device, verbose=False)[0]
        rows = boxes_of(result, path.stem, image.width, image.height)
        # A photograph with no boxes still has to count as done on resume.
        pending.extend(rows or [{"image_id": path.stem, "x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0, "conf": 0.0,
                                 "img_w": image.width, "img_h": image.height}])
        if count % FLUSH_EVERY == 0:
            flush()
            print(f"{count}/{len(paths)}", flush=True)
            torch.cuda.empty_cache()
    flush()
    print(f"listo -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
