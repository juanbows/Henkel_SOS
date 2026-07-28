"""Train the facing detector with Ultralytics YOLO."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/detection_yolo11m.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_path = config.pop("model")
    model = YOLO(model_path)
    model.train(**config)


if __name__ == "__main__":
    main()
