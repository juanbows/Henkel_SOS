"""Validate a YOLO-format detection dataset before training.

Reports per-split image/label counts, class distribution, box size
distribution, missing/empty labels, out-of-range labels, and class
imbalance. Draws a handful of sample images with boxes overlaid for a
quick visual sanity check.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml
from PIL import Image

SPLITS = ("train", "val", "test")
TINY_BOX_PX = 20
UNDERREPRESENTED_SHARE = 0.05
MAX_ISSUES_IN_REPORT = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--output", type=Path, default=Path("runs/reports/detection_dataset_report.md"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--samples", type=int, default=12)
    return parser.parse_args()


def load_class_names(data_config: Path) -> dict[int, str]:
    if not data_config.exists():
        return {}
    with data_config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    names = config.get("names", {})
    return {int(k): v for k, v in names.items()}


@dataclass
class BoxRecord:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    img_w: int
    img_h: int

    @property
    def px_w(self) -> float:
        return self.w * self.img_w

    @property
    def px_h(self) -> float:
        return self.h * self.img_h

    @property
    def x1(self) -> float:
        return (self.cx - self.w / 2) * self.img_w

    @property
    def y1(self) -> float:
        return (self.cy - self.h / 2) * self.img_h

    @property
    def x2(self) -> float:
        return (self.cx + self.w / 2) * self.img_w

    @property
    def y2(self) -> float:
        return (self.cy + self.h / 2) * self.img_h


@dataclass
class SplitStats:
    image_count: int = 0
    labeled: int = 0
    empty: int = 0
    missing: int = 0
    boxes: list[BoxRecord] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    sample_candidates: list[tuple[Path, list[BoxRecord]]] = field(default_factory=list)


def parse_label_file(path: Path, img_w: int, img_h: int, num_classes: int | None) -> tuple[list[BoxRecord], list[str]]:
    boxes: list[BoxRecord] = []
    issues: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            issues.append(f"{path}:{line_no}: expected 5 fields, got {len(fields)}")
            continue
        try:
            class_id = int(fields[0])
            cx, cy, w, h = (float(v) for v in fields[1:])
        except ValueError:
            issues.append(f"{path}:{line_no}: non-numeric label values")
            continue

        if num_classes is not None and not (0 <= class_id < num_classes):
            issues.append(f"{path}:{line_no}: class_id {class_id} out of range [0, {num_classes - 1}]")
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
            issues.append(f"{path}:{line_no}: coordinates out of range (0,1]: {fields[1:]}")
            continue

        box = BoxRecord(class_id=class_id, cx=cx, cy=cy, w=w, h=h, img_w=img_w, img_h=img_h)
        epsilon = 0.5
        if box.x1 < -epsilon or box.y1 < -epsilon or box.x2 > img_w + epsilon or box.y2 > img_h + epsilon:
            issues.append(f"{path}:{line_no}: box falls outside image bounds")
            continue

        boxes.append(box)
    return boxes, issues


def collect_split_stats(dataset_dir: Path, split: str, class_names: dict[int, str]) -> SplitStats:
    stats = SplitStats()
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    if not images_dir.exists():
        return stats

    num_classes = len(class_names) if class_names else None
    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file())
    stats.image_count = len(image_paths)

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        try:
            with Image.open(image_path) as image:
                img_w, img_h = image.size
        except Exception as exc:
            stats.issues.append(f"{image_path}: unreadable image ({exc})")
            continue

        if not label_path.exists():
            stats.missing += 1
            continue

        boxes, issues = parse_label_file(label_path, img_w, img_h, num_classes)
        stats.issues.extend(issues)
        if not boxes:
            stats.empty += 1
        else:
            stats.labeled += 1
            stats.boxes.extend(boxes)
            stats.sample_candidates.append((image_path, boxes))

    return stats


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(pct / 100 * (len(ordered) - 1)))))
    return ordered[index]


def draw_sample_boxes(image_path: Path, boxes: list[BoxRecord], class_names: dict[int, str], out_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        return
    for box in boxes:
        label = class_names.get(box.class_id, f"class_{box.class_id}")
        cv2.rectangle(image, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (0, 255, 0), 2)
        cv2.putText(image, label, (int(box.x1), max(0, int(box.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def render_markdown_report(
    stats_per_split: dict[str, SplitStats], class_names: dict[int, str], samples_dir: Path, sample_paths: list[Path]
) -> str:
    lines = ["# Detection dataset report", ""]

    if all(stats.image_count == 0 for stats in stats_per_split.values()):
        lines.append("No dataset found. Run `convert_cvat_to_yolo.py` first.")
        return "\n".join(lines) + "\n"

    lines.append("## Summary")
    lines.append("")
    lines.append("| split | images | labeled | empty | missing |")
    lines.append("|---|---:|---:|---:|---:|")
    for split, stats in stats_per_split.items():
        lines.append(f"| {split} | {stats.image_count} | {stats.labeled} | {stats.empty} | {stats.missing} |")
    lines.append("")

    lines.append("## Class distribution")
    lines.append("")
    all_boxes = [box for stats in stats_per_split.values() for box in stats.boxes]
    total_boxes = len(all_boxes)
    lines.append("| class_id | name | box_count | share_pct | flag |")
    lines.append("|---:|---|---:|---:|---|")
    if total_boxes == 0:
        lines.append("| - | - | 0 | - | no boxes found |")
    else:
        counts: dict[int, int] = {}
        for box in all_boxes:
            counts[box.class_id] = counts.get(box.class_id, 0) + 1
        for class_id in sorted(counts):
            count = counts[class_id]
            share = 100 * count / total_boxes
            name = class_names.get(class_id, f"class_{class_id}")
            flag = "[WARN] underrepresented" if share < UNDERREPRESENTED_SHARE * 100 else "[PASS]"
            lines.append(f"| {class_id} | {name} | {count} | {share:.1f} | {flag} |")
    lines.append("")

    lines.append("## Box size distribution (pixels)")
    lines.append("")
    lines.append("| split | p10 w | p50 w | p90 w | p10 h | p50 h | p90 h | tiny_box_pct |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for split, stats in stats_per_split.items():
        widths = [box.px_w for box in stats.boxes]
        heights = [box.px_h for box in stats.boxes]
        tiny = sum(1 for box in stats.boxes if box.px_w < TINY_BOX_PX or box.px_h < TINY_BOX_PX)
        tiny_pct = 100 * tiny / len(stats.boxes) if stats.boxes else 0.0
        lines.append(
            f"| {split} | {percentile(widths, 10):.0f} | {percentile(widths, 50):.0f} | {percentile(widths, 90):.0f} "
            f"| {percentile(heights, 10):.0f} | {percentile(heights, 50):.0f} | {percentile(heights, 90):.0f} "
            f"| {tiny_pct:.1f} |"
        )
    lines.append("")

    lines.append("## Data quality issues")
    lines.append("")
    all_issues = [issue for stats in stats_per_split.values() for issue in stats.issues]
    if not all_issues:
        lines.append("No issues found.")
    else:
        for issue in all_issues[:MAX_ISSUES_IN_REPORT]:
            lines.append(f"- {issue}")
        if len(all_issues) > MAX_ISSUES_IN_REPORT:
            lines.append(f"- ... +{len(all_issues) - MAX_ISSUES_IN_REPORT} more")
    lines.append("")

    lines.append("## Sample visualizations")
    lines.append("")
    if sample_paths:
        for path in sample_paths:
            lines.append(f"- {path}")
    else:
        lines.append("No labeled images available to sample.")
    lines.append("")

    lines.append("## Verdict")
    lines.append("")
    for split, stats in stats_per_split.items():
        if stats.image_count == 0:
            lines.append(f"- [WARN] {split}: no images found")
        elif stats.missing > 0:
            lines.append(f"- [WARN] {split}: {stats.missing} image(s) missing a label file")
        else:
            lines.append(f"- [PASS] {split}: all images have a label file")
    if all_issues:
        lines.append(f"- [WARN] {len(all_issues)} data quality issue(s) found — see above")
    else:
        lines.append("- [PASS] no out-of-range or malformed labels found")

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.data_config)

    stats_per_split = {split: collect_split_stats(args.dataset, split, class_names) for split in SPLITS}

    samples_dir = args.output.parent / "detection_dataset_samples"
    sample_paths: list[Path] = []
    candidates = [
        (split, image_path, boxes)
        for split, stats in stats_per_split.items()
        for image_path, boxes in stats.sample_candidates
    ]
    if candidates:
        rng = random.Random(42)
        rng.shuffle(candidates)
        for split, image_path, boxes in candidates[: args.samples]:
            out_path = samples_dir / f"{split}_{image_path.name}"
            draw_sample_boxes(image_path, boxes, class_names, out_path)
            sample_paths.append(out_path)

    report = render_markdown_report(stats_per_split, class_names, samples_dir, sample_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
