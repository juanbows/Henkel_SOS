"""Fine-tune a brand classifier on Claude's visual crop labels.

First real training pass for the recognizer, scoped to BRAND-level
classification (Sika / Sista / Afix / Topex / Pattex / Soudal / Pega Stic),
not exact SKU -- that's an explicit project decision: brand-level accuracy
is enough for a first share-of-shelf report, and skips the human-review
step that exact-SKU accuracy would need. Input is
data/processed/recognition/{train,val}/<brand>/*.jpg, built by
build_brand_dataset.py from Claude's own visual labels (no human
confirmation pass) -- so treat this as a bootstrap fine-tune, not a
final model, and look at the confusion matrix before trusting it blindly.

Deviates from configs/recognition_convnext_tiny.yaml's "supervised_contrastive"
loss: a direct N-way classification head (cross-entropy) is simpler, easier
to evaluate (plain accuracy / confusion matrix), and is a better fit for
"tell me the brand" than a contrastive embedding space, which matters for
nearest-neighbor SKU search (a different, later goal). Revisit if/when
exact-SKU embedding search is back in scope.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/recognition_convnext_tiny.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--freeze-backbone", action=argparse.BooleanOptionalAction, default=True,
        help="Freeze the pretrained backbone and only train the classification head. "
        "Default True: with ~1,500 training images across 7 classes, full fine-tuning at the "
        "configured lr destabilized training in testing (train accuracy went DOWN between "
        "epochs) -- linear-probing the head on top of frozen ImageNet features is far more "
        "stable at this dataset size.",
    )
    return parser.parse_args()


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, val_tf


def build_model(backbone_name: str, num_classes: int) -> nn.Module:
    model = timm.create_model(backbone_name, pretrained=True, num_classes=num_classes)
    return model


def class_weights(dataset: datasets.ImageFolder, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(num_classes)
    for _, label in dataset.samples:
        counts[label] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights


@dataclass
class EpochMetrics:
    train_loss: float
    val_loss: float
    val_accuracy: float


def run_epoch(model, loader, device, criterion, optimizer=None) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def confusion_matrix(model, loader, device, num_classes: int) -> torch.Tensor:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            for t, p in zip(labels, preds):
                cm[t, p] += 1
    return cm


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or config["epochs"]

    train_tf, val_tf = build_transforms(config["image_size"])
    train_ds = datasets.ImageFolder(config["train_dir"], transform=train_tf)
    val_ds = datasets.ImageFolder(config["val_dir"], transform=val_tf)
    assert train_ds.classes == val_ds.classes, "train/val class folders must match exactly"
    classes = train_ds.classes
    num_classes = len(classes)

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=4)

    model = build_model(config["backbone"], num_classes).to(device)

    trainable_params = model.parameters()
    lr = config["learning_rate"]
    if args.freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        trainable_params = model.head.parameters()
        lr = max(lr, 1e-3)  # head-only training tolerates (and benefits from) a higher lr
        n_trainable = sum(p.numel() for p in trainable_params)
        print(f"Backbone congelado -- entrenando solo model.head ({n_trainable:,} parametros) con lr={lr}")
        trainable_params = model.head.parameters()

    weights = class_weights(train_ds, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    project_dir = Path(config["project"]) / config["name"]
    project_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion, optimizer=None)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch:3d}/{epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.3f}  val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save only the trained part. With --freeze-backbone (the default), that's
            # just model.head (~7K params, a few KB) -- the backbone is still exactly
            # the stock pretrained weights, re-downloadable via timm, no need to ship a
            # 107MB full checkpoint (which GitHub's 100MB hard limit would reject anyway).
            state = model.head.state_dict() if args.freeze_backbone else model.state_dict()
            torch.save(state, project_dir / "best.pt")

    (project_dir / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    (project_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (project_dir / "model_meta.json").write_text(
        json.dumps({"backbone": config["backbone"], "head_only_checkpoint": args.freeze_backbone}, indent=2),
        encoding="utf-8",
    )

    best_state = torch.load(project_dir / "best.pt", map_location=device)
    if args.freeze_backbone:
        model.head.load_state_dict(best_state)
    else:
        model.load_state_dict(best_state)
    cm = confusion_matrix(model, val_loader, device, num_classes)
    cm_lines = ["," + ",".join(classes)]
    for i, row in enumerate(cm.tolist()):
        cm_lines.append(classes[i] + "," + ",".join(str(v) for v in row))
    (project_dir / "confusion_matrix.csv").write_text("\n".join(cm_lines), encoding="utf-8")

    per_class_recall = (cm.diag().float() / cm.sum(dim=1).clamp(min=1)).tolist()
    print(f"\nBest val accuracy: {best_val_acc:.3f}")
    print("Per-class recall (val):")
    for c, r in zip(classes, per_class_recall):
        print(f"  {c}: {r:.3f}")
    print(f"\nCheckpoint -> {project_dir / 'best.pt'}")
    print(f"Confusion matrix -> {project_dir / 'confusion_matrix.csv'}")


if __name__ == "__main__":
    main()
