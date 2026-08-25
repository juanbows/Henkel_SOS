"""Generate pseudo-labels for new photos using the current best detector.

Promotes the ad hoc pseudo-labeling logic used across bootstrap rounds
(conf=0.12, rescue pass at conf=0.06 when too few boxes come back) into a
reusable script. Defaults to self-labeling with whatever model_registry says
is currently active: our own best trained model already beats YOLO-World's
zero-shot recall/coverage on this dataset (round3: mAP50 0.79), so there's no
reason to keep using an external zero-shot model as the labeler going forward.

Self-training risk: a model with no negative signal against non-product
imagery (posters, graphics -- a documented known limitation) can reinforce
its own false positives round over round with nobody correcting it. Two
cheap mitigations, on by default:
  - --spot-check-fraction copies a human-reviewable sample (weighted toward
    box-count outliers, the highest-signal minutes of review time) instead
    of trusting every pseudo-label blindly.
  - model_registry.should_promote() gates promotion on a precision floor,
    not just mAP50-95, specifically to catch this kind of drift.

Output convention matches the existing bootstrap rounds on disk
(round{N}_full/{images,labels}/classes.txt) so assemble_yolo_dataset.py can
consume either a CVAT export or a directory produced by this script.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

from facings.detection import model_registry

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_CONF = 0.12
DEFAULT_RESCUE_CONF = 0.06
DEFAULT_RESCUE_THRESHOLD = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None, help="Defaults to model_registry.get_active_weights('detector').")
    parser.add_argument("--output", type=Path, required=True, help="e.g. data/interim/annotation_bootstrap/round5_full")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_bootstrap_producto.yaml"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--rescue-conf", type=float, default=DEFAULT_RESCUE_CONF)
    parser.add_argument("--rescue-threshold", type=int, default=DEFAULT_RESCUE_THRESHOLD)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--spot-check-fraction", type=float, default=0.1)
    parser.add_argument("--spot-check-min", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def label_one_image(
    model: YOLO, image_path: Path, imgsz: int, conf: float, rescue_conf: float, rescue_threshold: int, device: str
) -> tuple[list[str], float, bool]:
    results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, device=device, save=False, verbose=False)
    boxes = results[0].boxes
    conf_used = conf
    rescued = False

    if boxes is None or len(boxes) < rescue_threshold:
        rescue_results = model.predict(
            source=str(image_path), imgsz=imgsz, conf=rescue_conf, device=device, save=False, verbose=False
        )
        rescue_boxes = rescue_results[0].boxes
        if rescue_boxes is not None and (boxes is None or len(rescue_boxes) > len(boxes)):
            boxes = rescue_boxes
            conf_used = rescue_conf
            rescued = True

    lines = []
    if boxes is not None:
        for box in boxes:
            cls_idx = int(box.cls[0])
            cx, cy, w, h = box.xywhn[0].tolist()
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines, conf_used, rescued


def write_classes_file(data_config: Path, output: Path) -> None:
    with data_config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    names = config.get("names", {})
    ordered = [names[k] for k in sorted(names)]
    (output / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")


def select_spot_check_sample(report_rows: list[dict], fraction: float, minimum: int, seed: int) -> list[dict]:
    """Weighted toward box-count outliers (0 boxes or suspiciously many) --
    the highest-value minutes of a human's review time -- plus a random
    fill-in so the sample isn't entirely outlier-biased.
    """
    n = max(minimum, round(len(report_rows) * fraction))
    n = min(n, len(report_rows))
    if n == 0:
        return []

    by_count = sorted(report_rows, key=lambda r: r["num_boxes"])
    half = n // 2
    tail_n = n - half
    outliers = by_count[:half]
    if tail_n:
        outliers += by_count[-tail_n:]

    selected_names = {r["image"] for r in outliers}
    remaining = [r for r in report_rows if r["image"] not in selected_names]
    rng = random.Random(seed)
    extra_needed = n - len(outliers)
    extra = rng.sample(remaining, min(extra_needed, len(remaining))) if extra_needed > 0 else []

    return outliers + extra


def write_spot_check_report(sample: list[dict], round_name: str, output: Path, spot_check_dir: Path) -> Path:
    spot_check_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Pseudo-label spot check -- {round_name}", "",
        f"{len(sample)} image(s) sampled (box-count outliers + random fill-in), for human review before training.",
        "", "| image | num_boxes | conf_used | rescued |", "|---|---:|---:|---|",
    ]
    for row in sorted(sample, key=lambda r: r["num_boxes"]):
        src_image = output / "images" / row["image"]
        if src_image.exists():
            shutil.copy2(src_image, spot_check_dir / row["image"])
        lines.append(f"| {row['image']} | {row['num_boxes']} | {row['conf_used']} | {row['rescued']} |")
    report_path = spot_check_dir.parent / f"pseudo_label_spot_check_{round_name}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    weights_path = args.weights or model_registry.get_active_weights("detector")
    round_name = args.output.name

    (args.output / "images").mkdir(parents=True, exist_ok=True)
    (args.output / "labels").mkdir(parents=True, exist_ok=True)
    write_classes_file(args.data_config, args.output)

    model = YOLO(str(weights_path))
    images = list_images(args.images)

    report_rows = []
    for image_path in images:
        lines, conf_used, rescued = label_one_image(
            model, image_path, args.imgsz, args.conf, args.rescue_conf, args.rescue_threshold, args.device
        )
        shutil.copy2(image_path, args.output / "images" / image_path.name)
        (args.output / "labels" / f"{image_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        report_rows.append({
            "image": image_path.name, "num_boxes": len(lines), "conf_used": conf_used, "rescued": rescued,
        })

    report_path = args.output / "pseudo_label_report.csv"
    pd.DataFrame(report_rows).to_csv(report_path, index=False)

    sample = select_spot_check_sample(report_rows, args.spot_check_fraction, args.spot_check_min, args.seed)
    spot_check_dir = Path("runs/reports/pseudo_label_spot_check") / round_name
    spot_check_report = write_spot_check_report(sample, round_name, args.output, spot_check_dir)

    rescued_count = sum(1 for r in report_rows if r["rescued"])
    print(f"Labeled {len(report_rows)} image(s) with {weights_path}")
    print(f"  rescue pass (conf={args.rescue_conf}) triggered on {rescued_count} image(s)")
    print(f"Report -> {report_path}")
    print(f"Spot-check sample ({len(sample)} images) -> {spot_check_report}")


if __name__ == "__main__":
    main()
