"""Classify crops by brand using the fine-tuned model from train_embeddings.py.

Direct N-way classification (not FAISS/nearest-neighbor like classify_crop.py,
which does exact-SKU embedding search against the gallery). This is the
brand-level path: faster, and doesn't depend on gallery reference-image
quality the way the SKU path does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
from PIL import Image
from torchvision import transforms

DEFAULT_CHECKPOINT_DIR = Path("runs/recognition/convnext_tiny_sku_embeddings")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_model(checkpoint_dir: Path, device: str) -> tuple[torch.nn.Module, list[str]]:
    classes = json.loads((checkpoint_dir / "classes.json").read_text(encoding="utf-8"))
    meta_path = checkpoint_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"backbone": "convnext_tiny", "head_only_checkpoint": True}

    # head_only_checkpoint: best.pt only has the trained classification head (a few KB) --
    # the backbone is unmodified stock pretrained weights, loaded fresh via timm. See
    # train_embeddings.py's save logic for why (avoids a 107MB checkpoint for ~7K trained params).
    pretrained_backbone = meta["head_only_checkpoint"]
    model = timm.create_model(meta["backbone"], pretrained=pretrained_backbone, num_classes=len(classes))
    state_dict = torch.load(checkpoint_dir / "best.pt", map_location=device)
    if meta["head_only_checkpoint"]:
        model.head.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, classes


def build_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def classify_images(model, classes: list[str], transform, images: list[Image.Image], device: str, batch_size: int = 32) -> list[dict]:
    results = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        tensors = torch.stack([transform(im.convert("RGB")) for im in batch]).to(device)
        logits = model(tensors)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_idx = probs.max(dim=1)
        for p, idx in zip(top_probs.tolist(), top_idx.tolist()):
            results.append({"brand": classes[idx], "confidence": round(p, 4)})
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/inference/brand_predictions.csv"))
    return parser.parse_args()


def main() -> None:
    import pandas as pd

    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    model, classes = load_model(args.checkpoint_dir, device)
    transform = build_transform()

    paths = sorted(p for p in args.crops.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    images = [Image.open(p) for p in paths]
    results = classify_images(model, classes, transform, images, device)

    rows = [{"filename": p.name, **r} for p, r in zip(paths, results)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Classified {len(rows)} crop(s) -> {args.output}")


if __name__ == "__main__":
    main()
