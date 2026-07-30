"""Index SKU gallery embeddings with FAISS.

Bootstrap mode: embeddings come from a pretrained timm backbone (no training
required). See docs/plan-scripts-modelo.md section 7.4 for the output contract.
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

GALLERY_COLUMNS = ["image_id", "sku_id", "brand", "line", "product_name", "source", "image_path", "sku_status"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, default=Path("data/processed/gallery/gallery.csv"))
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("data/processed/gallery"))
    return parser.parse_args()


def load_gallery_csv(gallery_path: Path) -> pd.DataFrame:
    if not gallery_path.exists():
        return pd.DataFrame(columns=GALLERY_COLUMNS)
    df = pd.read_csv(gallery_path, dtype=str)
    for column in GALLERY_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    if len(embeddings):
        index.add(embeddings)
    return index


def save_outputs(
    index: faiss.Index,
    kept_df: pd.DataFrame,
    embeddings: np.ndarray,
    output_dir: Path,
    backbone: str,
    weights: Path | None,
    image_size: int,
    embedding_dim: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "faiss.index"))

    embeddings_df = kept_df[["image_id", "sku_id", "brand"]].reset_index(drop=True).copy()
    embeddings_df["embedding"] = list(embeddings.astype("float32"))
    embeddings_df.to_parquet(output_dir / "embeddings.parquet", index=False)

    meta = {
        "backbone": backbone,
        "weights": str(weights) if weights else None,
        "image_size": image_size,
        "embedding_dim": embedding_dim,
        "faiss_metric": "inner_product",
        "num_vectors": int(index.ntotal),
    }
    (output_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    gallery_df = load_gallery_csv(args.gallery)
    if not args.gallery.exists() or gallery_df.empty:
        print(f"WARNING: gallery empty or missing at {args.gallery} — building a 0-vector index.", file=sys.stderr)

    model = load_backbone(args.backbone, args.weights, device)
    validate_image_size(model, args.image_size)
    embedding_dim = getattr(model, "num_features", 0)

    if gallery_df.empty:
        embeddings = np.zeros((0, embedding_dim), dtype="float32")
        kept_df = gallery_df
    else:
        transform = build_transform(model, args.image_size)
        image_paths = [Path(p) for p in gallery_df["image_path"]]
        embeddings, ok_indices = embed_image_paths(model, transform, image_paths, device, args.batch_size)
        kept_df = gallery_df.iloc[ok_indices].reset_index(drop=True)
        if len(kept_df) != len(gallery_df):
            print(
                f"WARNING: {len(gallery_df) - len(kept_df)} gallery image(s) skipped (unreadable) — "
                "excluded from the index.",
                file=sys.stderr,
            )

    index = build_faiss_index(embeddings)
    save_outputs(index, kept_df, embeddings, args.output, args.backbone, args.weights, args.image_size, embedding_dim)

    print(f"Indexed {index.ntotal} embedding(s), dim={embedding_dim}, backbone={args.backbone}")
    print(f"Output -> {args.output}")


if __name__ == "__main__":
    main()
