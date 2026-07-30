"""Shared pretrained-backbone embedding extraction for the bootstrap SKU recognizer.

Both index_faiss.py (indexing the gallery) and classify_crop.py (querying it) must
load the exact same backbone/preprocessing, or similarity scores silently degrade
with no error. This module is the single place that logic lives.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

DEFAULT_BACKBONE = "vit_base_patch14_dinov2.lvd142m"
DEFAULT_IMAGE_SIZE = 224


@dataclass(frozen=True)
class BackboneConfig:
    backbone: str
    weights: Path | None
    image_size: int
    device: str
    embedding_dim: int


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def validate_image_size(model: torch.nn.Module, image_size: int) -> None:
    patch_embed = getattr(model, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", None) if patch_embed is not None else None
    if not patch_size:
        return
    patch_h = patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size
    if image_size % patch_h != 0:
        raise ValueError(
            f"--image-size {image_size} is not divisible by the backbone's patch size {patch_h}."
        )


def load_backbone(backbone: str, weights: Path | None, device: str) -> torch.nn.Module:
    model = timm.create_model(
        backbone,
        pretrained=weights is None,
        num_classes=0,
        dynamic_img_size=True,
    )
    if weights is not None:
        state_dict = torch.load(weights, map_location="cpu")
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint at {weights} does not match backbone architecture {backbone!r}: {exc}"
            ) from exc
    model.to(device)
    model.eval()
    return model


def build_transform(model: torch.nn.Module, image_size: int):
    config = timm.data.resolve_data_config({"input_size": (3, image_size, image_size)}, model=model)
    return timm.data.create_transform(**config)


def embed_image_paths(
    model: torch.nn.Module,
    transform,
    image_paths: list[Path],
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, list[int]]:
    """Returns (embeddings, ok_indices). ok_indices maps each output row back to its
    position in image_paths — unreadable images are skipped, never raised."""
    embedding_chunks: list[np.ndarray] = []
    ok_indices: list[int] = []
    batch_tensors: list[torch.Tensor] = []
    batch_indices: list[int] = []

    def flush() -> None:
        nonlocal batch_tensors, batch_indices
        if not batch_tensors:
            return
        batch = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            features = model(batch)
        features = features.cpu().numpy().astype("float32")
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        zero_norm = norms == 0
        if np.any(zero_norm):
            print(
                f"WARNING: {int(zero_norm.sum())} zero-norm embedding(s) in batch — left unnormalized.",
                file=sys.stderr,
            )
        safe_norms = np.where(zero_norm, 1.0, norms)
        embedding_chunks.append(features / safe_norms)
        ok_indices.extend(batch_indices)
        batch_tensors = []
        batch_indices = []

    for index, path in enumerate(image_paths):
        try:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB"))
        except Exception as exc:
            print(f"WARNING: skipping unreadable image {path}: {exc}", file=sys.stderr)
            continue
        batch_tensors.append(tensor)
        batch_indices.append(index)
        if len(batch_tensors) >= batch_size:
            flush()
    flush()

    if not embedding_chunks:
        embedding_dim = getattr(model, "num_features", 0)
        return np.zeros((0, embedding_dim), dtype="float32"), []

    return np.concatenate(embedding_chunks, axis=0), ok_indices
