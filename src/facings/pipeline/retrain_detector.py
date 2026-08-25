"""Orchestrates the detector retraining loop end-to-end.

Chains: sync new photos from Supabase -> normalize -> pseudo-label with the
current active model -> split -> assemble dataset -> validate -> train ->
compare against the active model on the current val set -> promote only if
genuinely better.

Manual, on-demand only by design (no cron): this is a single local GPU box,
training takes real GPU-minutes, and a human needs to review the dataset
validation report and pseudo-label spot-check sample before that training
run is worth kicking off -- the same review step that made every round in
this project trustworthy so far. Each stage below stays independently
runnable via its own script/CLI; this just chains them with the checkpoints
a human would insert by hand anyway, invoked as subprocesses so a failure in
one stage can't corrupt state from a previous one silently.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from facings.db.supabase_client import get_supabase_client
from facings.detection import model_registry

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNCED_DIR = Path("data/raw/photos_synced")
NORMALIZED_DIR = Path("data/interim/normalized_photos")
SPLITS_DIR = Path("data/splits")
DATASET_DIR = Path("data/processed/detection_yolo")
DATA_CONFIG = Path("configs/data_bootstrap_producto.yaml")
ANNOTATION_ROOT = Path("data/interim/annotation_bootstrap")
# normalize_photos.py's --report always OVERWRITES (never appends), so
# pointing a narrow --input run (just the synced photos) at the canonical
# runs/reports/normalize_photos_summary.csv would silently truncate the real,
# full-dataset report down to just this run's rows. Write to a scoped path
# instead and merge it into the canonical report ourselves (see
# merge_normalize_report below).
CANONICAL_NORMALIZE_REPORT = Path("runs/reports/normalize_photos_summary.csv")
SYNC_NORMALIZE_REPORT = Path("runs/reports/normalize_photos_summary_sync.csv")
# Ultralytics resolves save_dir as <runs_dir>/<project>/<name>, and this
# project's global Ultralytics settings default runs_dir to runs/detect --
# verified on disk: every past round landed at runs/detect/runs/detection/<name>/,
# not runs/detection/<name>/ as the yaml's `project: runs/detection` alone
# would suggest. Matching that here, not guessing.
TRAINING_OUTPUT_ROOT = Path("runs/detect/runs/detection")

DEFAULT_MIN_NEW_PHOTOS = 15  # empirical floor: round2->round3 (+16 photos) is the smallest batch with a measured mAP50-95 gain in this project's own history.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-new-photos", type=int, default=DEFAULT_MIN_NEW_PHOTOS)
    parser.add_argument("--skip-sync", action="store_true", help="Skip pulling from Supabase; use whatever's already in data/raw/ (manual batch drop workflow).")
    parser.add_argument("--round-name", type=str, default=None, help="Defaults to the next roundN_full.")
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--spot-check-fraction", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true", help="Sync + normalize + count new photos, then stop. No GPU work.")
    parser.add_argument("--force", action="store_true", help="Bypass --min-new-photos entirely (no prompt).")
    parser.add_argument("--yes", action="store_true", help="Auto-confirm every prompt (for scripted use).")
    return parser.parse_args()


def run_step(module: str, *step_args: str) -> None:
    cmd = [sys.executable, "-m", module, *step_args]
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def list_images(images_dir: Path) -> set[str]:
    if not images_dir.exists():
        return set()
    return {p.name for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}


def confirm(prompt: str, auto_yes: bool) -> bool:
    if auto_yes:
        return True
    try:
        return input(f"{prompt} [y/N] ").strip().lower() == "y"
    except EOFError:
        print("(no input available, treating as 'no' -- pass --yes to auto-confirm)")
        return False


def merge_normalize_report(sync_report: Path, canonical_report: Path) -> None:
    """Fold the sync-only normalize report into the canonical one instead of
    letting normalize_photos.py's overwrite-only --report clobber it. Keyed
    by source_path (always populated, unlike normalized_name which is blank
    for skipped/error rows and would wrongly collapse them all together),
    newest (sync) row wins on conflict.
    """
    if not sync_report.exists():
        return
    new_rows = pd.read_csv(sync_report, dtype=str)
    if canonical_report.exists():
        existing = pd.read_csv(canonical_report, dtype=str)
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(subset="source_path", keep="last")
    else:
        combined = new_rows
    canonical_report.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(canonical_report, index=False)


def next_round_name() -> str:
    existing = ANNOTATION_ROOT.glob("round*_full") if ANNOTATION_ROOT.exists() else []
    numbers = []
    for path in existing:
        digits = "".join(c for c in path.name.split("_")[0] if c.isdigit())
        if digits:
            numbers.append(int(digits))
    next_n = (max(numbers) + 1) if numbers else 1
    return f"round{next_n}_full"


def write_round_config(round_name: str, args: argparse.Namespace) -> Path:
    config = {
        "model": args.model,
        "data": str(DATA_CONFIG),
        "imgsz": 1280,
        "epochs": args.epochs,
        "batch": args.batch,
        "patience": 25,
        "device": args.device,
        "workers": 4,
        "project": "runs/detection",
        "name": round_name,
        "amp": True,
        "cache": False,
        "cos_lr": True,
        "close_mosaic": 15,
    }
    config_path = Path("configs") / f"detection_{round_name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def main() -> None:
    args = parse_args()

    before = list_images(NORMALIZED_DIR)

    if not args.skip_sync:
        run_step("facings.data.sync_photos_from_supabase")
    run_step(
        "facings.data.normalize_photos",
        "--input", str(SYNCED_DIR), "--output", str(NORMALIZED_DIR),
        "--metadata", "data/raw/metadata/photos_synced.csv",
        "--report", str(SYNC_NORMALIZE_REPORT),
    )
    merge_normalize_report(SYNC_NORMALIZE_REPORT, CANONICAL_NORMALIZE_REPORT)

    after = list_images(NORMALIZED_DIR)
    new_count = len(after - before)

    if new_count < args.min_new_photos and not args.force:
        print(f"\nOnly {new_count} new photo(s) since the last run (below --min-new-photos {args.min_new_photos}).")
        if not confirm("Continue anyway?", args.yes):
            print("Stopping.")
            return

    if args.dry_run:
        print(f"\n[dry-run] {new_count} new photo(s) ready. Stopping before any GPU work.")
        return

    round_name = args.round_name or next_round_name()
    round_dir = ANNOTATION_ROOT / round_name

    run_step("facings.data.build_splits", "--images", str(NORMALIZED_DIR), "--output", str(SPLITS_DIR))

    active_weights = model_registry.get_active_weights("detector")
    run_step(
        "facings.detection.generate_pseudo_labels",
        "--images", str(NORMALIZED_DIR), "--output", str(round_dir),
        "--weights", str(active_weights), "--spot-check-fraction", str(args.spot_check_fraction),
    )

    run_step(
        "facings.data.assemble_yolo_dataset",
        "--source", str(round_dir), "--source-format", "yolo_labels",
        "--splits", str(SPLITS_DIR), "--output", str(DATASET_DIR), "--data-config", str(DATA_CONFIG),
    )

    dataset_report = Path("runs/reports") / f"detection_dataset_report_{round_name}.md"
    run_step(
        "facings.data.validate_detection_dataset",
        "--dataset", str(DATASET_DIR), "--data-config", str(DATA_CONFIG), "--output", str(dataset_report),
    )

    spot_check_report = Path("runs/reports") / f"pseudo_label_spot_check_{round_name}.md"
    print(f"\nDataset assembled and validated. Report: {dataset_report}")
    print(f"Spot-check sample: {spot_check_report}")
    if not confirm("Proceed to training?", args.yes):
        print("Stopping before training.")
        return

    train_config_path = write_round_config(round_name, args)
    run_step("facings.detection.train_yolo", "--config", str(train_config_path))

    candidate_weights = REPO_ROOT / TRAINING_OUTPUT_ROOT / round_name / "weights/best.pt"
    if not candidate_weights.exists():
        print(f"ERROR: expected trained weights not found at {candidate_weights}", file=sys.stderr)
        sys.exit(1)

    print("\nRe-evaluating active and candidate models on the current val split (never compare stale results.csv rows across rounds)...")
    active_eval = model_registry.evaluate(active_weights, DATA_CONFIG, device=args.device)
    candidate_eval = model_registry.evaluate(candidate_weights, DATA_CONFIG, device=args.device)
    should_promote, reason = model_registry.should_promote(candidate_eval, active_eval)

    git_commit = model_registry.current_git_commit()
    client = get_supabase_client(use_service_role=True)
    model_registry.write_model_version_row(
        client,
        model_name=f"{args.model.split('.')[0]}_producto",
        model_type="detector",
        version=round_name,
        weights_path=candidate_weights,
        metrics=candidate_eval,
        git_commit=git_commit,
        promoted=should_promote,
        rejected_reason=None if should_promote else reason,
    )

    if should_promote:
        model_registry.promote(
            candidate_weights, candidate_eval, model_type="detector", round_name=round_name,
            git_commit=git_commit,
            trained_on={
                "num_train_images": len(list_images(DATASET_DIR / "images" / "train")),
                "config": str(train_config_path),
            },
        )
        print(f"\nPROMOTED: {reason}")
        print("Restart the FastAPI process (uvicorn facings.app.api:app) to serve the new model.")
    else:
        print(f"\nNOT promoted: {reason}")
        print(f"Candidate weights kept at {candidate_weights} for inspection.")


if __name__ == "__main__":
    main()
