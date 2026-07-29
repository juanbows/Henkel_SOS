"""Export a trained facing detector to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=1280)
    return parser.parse_args()


def _place_output(exported_path: Path, output: Path | None) -> Path:
    if output is None or output == exported_path:
        return exported_path
    output.parent.mkdir(parents=True, exist_ok=True)
    return exported_path.replace(output)


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    exported_path = Path(model.export(format="onnx", imgsz=args.imgsz))
    final_path = _place_output(exported_path, args.output)
    print(f"Exported ONNX model to {final_path}")


if __name__ == "__main__":
    main()
