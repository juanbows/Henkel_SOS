"""Train the facing detector with Ultralytics YOLO."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/detection_r8.yaml"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None,
                        help="A run's weights/last.pt: continue it where it stopped, with its own settings.")
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    overrides = {
        "device": args.device,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "project": args.project,
        "name": args.name,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    args = parse_args()
    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config = apply_overrides(config, args)

    model_path = config.pop("model")
    model = YOLO(model_path)
    model.train(**config)


if __name__ == "__main__":
    main()
