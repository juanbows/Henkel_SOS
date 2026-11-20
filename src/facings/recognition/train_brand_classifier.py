"""Train the brand classifier end to end on what the old one could not see.

Differences from train_embeddings.py, each answering something measured on the blind
test (see evaluate_blind_test.py), where the old model called 29.9% of real products
"No identificado" against about 14% true:

- Fine-tunes the last backbone stage. The old model trained a 4.6K-parameter head on
  frozen ImageNet features: nothing in it could learn to read these labels.
- Letterboxes instead of center-cropping, and at 288 px. Worth little accuracy on its
  own, but "Otros" and "Sika" improve because the whole package stays in frame.
- No horizontal flip. A mirrored label is not a label this model will ever meet.
- Jitters the box instead of the image, because in use the crop comes from a detector
  whose boxes are off by a little, and sometimes by a lot.
- Label smoothing, because the training labels are known to hold mistakes.
- A "No producto" class, so the model that already looks at every box can also throw
  out the ones that are not products, at no extra inference cost.

Selection uses macro recall on a dev set labelled blind from photographs held out by
day, when one is configured. With accuracy, the model that ignores the rare classes wins,
and the old validation set is too noisy to pick an epoch: it chose epoch 2 of 20.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import timm
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from facings.recognition.classify_brand import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True
NOT_PRODUCT = "No producto"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


class JitterBox:
    """Shave random fractions off each side, like a detector box that landed slightly off."""

    def __init__(self, max_fraction: float = 0.12) -> None:
        self.max_fraction = max_fraction

    def __call__(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        left, right = (int(w * random.uniform(0, self.max_fraction)) for _ in range(2))
        top, bottom = (int(h * random.uniform(0, self.max_fraction)) for _ in range(2))
        return image.crop((left, top, max(left + 1, w - right), max(top + 1, h - bottom)))


def build_transforms(size: int) -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train = transforms.Compose([
        JitterBox(),
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.02),
        PadToSquare(size),
        # After the padding: a labelled crop can be a few pixels wide, smaller than the kernel.
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.3, 1.6))], p=0.3),
        transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.85, 1.1)),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    evaluate = transforms.Compose([PadToSquare(size), transforms.ToTensor(), normalize])
    return train, evaluate


def balanced_sampler(dataset: datasets.ImageFolder, power: float) -> WeightedRandomSampler:
    """Square-root balancing: rare classes get seen more without being memorised."""
    counts = torch.bincount(torch.tensor(dataset.targets), minlength=len(dataset.classes)).float()
    weights = (1.0 / counts.clamp(min=1)) ** power
    return WeightedRandomSampler(weights[torch.tensor(dataset.targets)], num_samples=len(dataset), replacement=True)


def set_trainable(model: nn.Module, prefixes: list[str]) -> list[str]:
    trained = []
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(p) for p in [*prefixes, "head"])
        if param.requires_grad:
            trained.append(name)
    return trained


def freeze_stable_parts(model: nn.Module, prefixes: list[str]) -> None:
    """Keep frozen stages out of train mode, so stochastic depth does not touch them."""
    for name, module in model.named_modules():
        if name and not any(name.startswith(p) or p.startswith(name) for p in [*prefixes, "head"]):
            module.eval()


@torch.no_grad()
def evaluate(model, loader, device, classes: list[str]) -> dict:
    model.eval()
    n = len(classes)
    cm = torch.zeros(n, n, dtype=torch.long)
    for images, labels in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        for truth, predicted in zip(labels, logits.argmax(1).cpu()):
            cm[truth, predicted] += 1
    recall = (cm.diag().float() / cm.sum(1).clamp(min=1)).tolist()
    seen = cm.sum(1) > 0
    legacy = [i for i, c in enumerate(classes) if c != NOT_PRODUCT]
    return {
        "accuracy": (cm.diag().sum() / cm.sum()).item(),
        # The score to compare against the 85.6%: same crops, same six classes.
        "legacy_six_class_accuracy": (cm.diag()[legacy].sum() / cm[legacy].sum().clamp(min=1)).item(),
        "macro_recall": sum(r for r, s in zip(recall, seen) if s) / max(1, int(seen.sum())),
        "recall": dict(zip(classes, [round(r, 4) for r in recall])),
        "confusion": cm.tolist(),
    }


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or config["epochs"]
    batch_size = args.batch_size or config["batch_size"]
    size, prefixes = config["image_size"], config["unfreeze_prefixes"]

    train_tf, val_tf = build_transforms(size)
    train_ds = datasets.ImageFolder(config["train_dir"], transform=train_tf)
    val_ds = datasets.ImageFolder(config["val_dir"], transform=val_tf)
    if train_ds.classes != val_ds.classes:
        raise ValueError(f"train and val classes differ: {train_ds.classes} vs {val_ds.classes}")
    classes = train_ds.classes
    dev_ds = None
    if config.get("dev_dir"):
        dev_ds = datasets.ImageFolder(config["dev_dir"], transform=val_tf)
        if dev_ds.classes != classes:
            raise ValueError(f"dev classes differ: {dev_ds.classes}")
    print(f"{len(train_ds)} train, {len(val_ds)} val, {len(dev_ds) if dev_ds else 0} dev, clases {classes}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=config.get("workers", 6), pin_memory=True,
                              sampler=balanced_sampler(train_ds, config.get("balance_power", 0.5)), drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True,
                            persistent_workers=True)

    dev_loader = DataLoader(dev_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2) if dev_ds else None

    model = timm.create_model(config["backbone"], pretrained=True, num_classes=len(classes),
                              drop_path_rate=config.get("drop_path", 0.1)).to(device)
    trained_names = set(set_trainable(model, prefixes))
    head, body = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (head if name.startswith("head") else body).append(param)
    print(f"entrenando {sum(p.numel() for p in head + body):,} parametros ({prefixes} + head)", flush=True)

    optimizer = torch.optim.AdamW(
        [{"params": head, "lr": config["head_lr"]}, {"params": body, "lr": config["backbone_lr"]}],
        weight_decay=config["weight_decay"],
    )
    steps = epochs * len(train_loader)
    warmup = max(1, min(500, steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / warmup, 1.0) * max(
        0.01, 0.5 * (1 + torch.cos(torch.tensor(3.14159 * step / steps)).item())))
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.1))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    output = Path(config["project"]) / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    (output / "model_meta.json").write_text(json.dumps({
        "backbone": config["backbone"], "head_only_checkpoint": False, "trained_prefixes": prefixes,
        "image_size": size, "preprocess": "pad",
    }, indent=2), encoding="utf-8")

    best, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        freeze_stable_parts(model, prefixes)
        total, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = criterion(model(images), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(labels)
            seen += len(labels)

        metrics = evaluate(model, val_loader, device, classes)
        dev_metrics = evaluate(model, dev_loader, device, classes) if dev_loader else metrics
        history.append({"epoch": epoch, "train_loss": total / seen, **{k: v for k, v in metrics.items() if k != "confusion"},
                        "dev_accuracy": dev_metrics["accuracy"], "dev_macro_recall": dev_metrics["macro_recall"]})
        print(f"epoch {epoch:2d}/{epochs} loss={total / seen:.3f} val6={metrics['legacy_six_class_accuracy']:.4f} "
              f"dev={dev_metrics['accuracy']:.4f} dev_macro={dev_metrics['macro_recall']:.4f} "
              + " ".join(f"{c[:5]}={r:.2f}" for c, r in dev_metrics["recall"].items()), flush=True)
        (output / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

        if dev_metrics["macro_recall"] > best:
            best = dev_metrics["macro_recall"]
            # Only what changed travels, at half precision: 30 MB instead of a 107 MB file
            # GitHub would refuse. The rest of the backbone is stock timm weights.
            state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()
                     if k in trained_names}
            torch.save(state, output / "best.pt")
            (output / "best_metrics.json").write_text(json.dumps({"epoch": epoch, **metrics, "dev": dev_metrics}, indent=1), encoding="utf-8")

    print(f"mejor macro_recall {best:.4f} -> {output}", flush=True)


if __name__ == "__main__":
    main()
