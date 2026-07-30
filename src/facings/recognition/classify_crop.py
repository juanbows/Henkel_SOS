"""Classify crops against the SKU gallery via FAISS similarity search.

Bootstrap mode: uses the same pretrained backbone recorded in index_meta.json
(see index_faiss.py). Output matches docs/plan-scripts-modelo.md section 11
(sku_predictions.csv contract).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from facings.recognition.embedding_backbone import (
    DEFAULT_BACKBONE,
    DEFAULT_IMAGE_SIZE,
    build_transform,
    embed_image_paths,
    load_backbone,
    resolve_device,
    validate_image_size,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
OUTPUT_COLUMNS = [
    "image_id",
    "box_id",
    "sku_top1",
    "score_top1",
    "sku_top2",
    "score_top2",
    "sku_top3",
    "score_top3",
    "status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("data/processed/gallery/faiss.index"))
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.60)
    parser.add_argument("--unknown-threshold", type=float, default=0.40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/inference/sku_predictions.csv"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_index_meta(index_path: Path) -> dict:
    meta_path = index_path.parent / "index_meta.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def resolve_runtime_config(args: argparse.Namespace, meta: dict) -> dict:
    resolved = {
        "backbone": meta.get("backbone", DEFAULT_BACKBONE),
        "weights": Path(meta["weights"]) if meta.get("weights") else None,
        "image_size": meta.get("image_size", DEFAULT_IMAGE_SIZE),
    }

    conflicts = []
    if args.backbone is not None and meta.get("backbone") and args.backbone != meta["backbone"]:
        conflicts.append(f"--backbone {args.backbone!r} != index_meta.json backbone {meta['backbone']!r}")
    if args.image_size is not None and meta.get("image_size") and args.image_size != meta["image_size"]:
        conflicts.append(f"--image-size {args.image_size} != index_meta.json image_size {meta['image_size']}")
    if conflicts and not args.force:
        raise ValueError(
            "Runtime config conflicts with the index's recorded config (pass --force to override "
            "at your own risk — mismatched backbones produce meaningless similarity scores):\n"
            + "\n".join(conflicts)
        )

    if args.backbone is not None:
        resolved["backbone"] = args.backbone
    if args.weights is not None:
        resolved["weights"] = args.weights
    if args.image_size is not None:
        resolved["image_size"] = args.image_size
    return resolved


def load_gallery_lookup(index_path: Path, embeddings_override: Path | None) -> pd.DataFrame:
    embeddings_path = embeddings_override or (index_path.parent / "embeddings.parquet")
    if not embeddings_path.exists():
        return pd.DataFrame(columns=["image_id", "sku_id", "brand"])
    return pd.read_parquet(embeddings_path, columns=["image_id", "sku_id", "brand"])


def iter_crop_images(crops_dir: Path) -> list[Path]:
    if not crops_dir.exists():
        return []
    return sorted(p for p in crops_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def parse_crop_filename(path: Path) -> tuple[str, str]:
    stem = path.stem
    if "__box" in stem:
        image_id, _, box_part = stem.rpartition("__box")
        if image_id and box_part:
            return image_id, box_part
    print(
        f"WARNING: could not parse '<image_id>__box<box_id>' from {path.name} — using fallback naming.",
        file=sys.stderr,
    )
    return stem, "0"


def classify_batch(
    index: faiss.Index,
    gallery_lookup: pd.DataFrame,
    query_embeddings: np.ndarray,
    low_thr: float,
    unk_thr: float,
) -> list[dict]:
    num_queries = len(query_embeddings)
    if index.ntotal == 0 or num_queries == 0:
        scores = np.zeros((num_queries, 0), dtype="float32")
        ids = np.zeros((num_queries, 0), dtype="int64")
    else:
        k = min(3, index.ntotal)
        scores, ids = index.search(query_embeddings, k)

    results = []
    for row_scores, row_ids in zip(scores, ids):
        row: dict = {}
        for slot in range(3):
            sku_key = f"sku_top{slot + 1}"
            score_key = f"score_top{slot + 1}"
            if slot < len(row_ids) and row_ids[slot] != -1:
                gallery_id = int(row_ids[slot])
                row[sku_key] = gallery_lookup.iloc[gallery_id]["sku_id"]
                row[score_key] = float(row_scores[slot])
            else:
                row[sku_key] = None
                row[score_key] = None

        top1_score = row["score_top1"]
        if top1_score is None:
            status = "unknown"
        elif top1_score >= low_thr:
            status = "predicted"
        elif top1_score >= unk_thr:
            status = "low_confidence"
        else:
            status = "unknown"
        row["status"] = status
        results.append(row)
    return results


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    crop_paths = iter_crop_images(args.crops)
    if not crop_paths:
        print(f"WARNING: no crop images found under {args.crops} — writing empty predictions CSV.", file=sys.stderr)
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(args.output, index=False)
        return

    meta = load_index_meta(args.index)
    if not meta:
        print(f"WARNING: no index_meta.json found next to {args.index} — using CLI/defaults for backbone config.", file=sys.stderr)
    cfg = resolve_runtime_config(args, meta)

    gallery_lookup = load_gallery_lookup(args.index, args.embeddings)

    if not args.index.exists():
        print(f"WARNING: FAISS index not found at {args.index} — marking all crops as 'unknown'.", file=sys.stderr)
        index = faiss.IndexFlatIP(1)
    else:
        index = faiss.read_index(str(args.index))

    model = load_backbone(cfg["backbone"], cfg["weights"], device)
    validate_image_size(model, cfg["image_size"])
    transform = build_transform(model, cfg["image_size"])

    embeddings, ok_indices = embed_image_paths(model, transform, crop_paths, device, args.batch_size)
    kept_paths = [crop_paths[i] for i in ok_indices]
    skipped = len(crop_paths) - len(kept_paths)
    if skipped:
        print(f"WARNING: {skipped} crop(s) skipped (unreadable).", file=sys.stderr)

    classified = classify_batch(
        index, gallery_lookup, embeddings, args.low_confidence_threshold, args.unknown_threshold
    )

    rows = []
    for path, result in zip(kept_paths, classified):
        image_id, box_id = parse_crop_filename(path)
        rows.append({"image_id": image_id, "box_id": box_id, **result})

    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(args.output, index=False)
    print(f"Classified {len(rows)} crop(s) -> {args.output}")


if __name__ == "__main__":
    main()
