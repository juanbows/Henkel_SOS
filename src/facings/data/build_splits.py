"""Build deterministic, group-aware train/val/test splits.

Photos are grouped by store + capture date so that near-duplicate shots from
the same gondola visit never straddle two splits. Photos with no metadata
match each become their own singleton group.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

METADATA_COLUMNS = ["photo_id", "file_name", "store_id", "capture_date", "device", "section", "notes"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# normalize_photos.py renames files (photo_000001.jpg, ...), so matching images
# back to store/date metadata by the *original* file_name only works against
# its own report (keyed by `normalized_name`). data/raw/metadata/photos.csv
# (keyed by `file_name`) is kept as a fallback for callers who point --images
# at a folder that still uses the original file names.
DEFAULT_METADATA = Path("runs/reports/normalize_photos_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    return parser.parse_args()


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        return pd.DataFrame(columns=METADATA_COLUMNS)
    df = pd.read_csv(metadata_path, dtype=str)
    for column in METADATA_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df


def index_metadata_by_image_name(metadata: pd.DataFrame) -> dict[str, pd.Series]:
    """Key metadata rows by whichever filename column matches names in --images.

    Prefers `normalized_name` (present in normalize_photos_summary.csv, and the
    only column that actually matches files under data/interim/normalized_photos)
    and falls back to `file_name` (the raw photos.csv schema).

    normalize_photos.py's dedup means several source rows can share the same
    `normalized_name` (the kept original plus any duplicate_skipped copies,
    which carry no metadata match of their own) — once a row with real
    store/date metadata is found for a key, later blank rows must not
    overwrite it.
    """
    key_column = "normalized_name" if "normalized_name" in metadata.columns else "file_name"
    by_name: dict[str, pd.Series] = {}
    for _, row in metadata.iterrows():
        key = row.get(key_column)
        if pd.isna(key):
            continue
        existing = by_name.get(key)
        if existing is None or (pd.isna(existing.get("store_id")) and pd.notna(row.get("store_id"))):
            by_name[key] = row
    return by_name


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def build_group_key(stem: str, metadata_row: pd.Series | None) -> str:
    if metadata_row is None:
        return f"UNKNOWN_{stem}"
    store_id = metadata_row.get("store_id")
    capture_date = metadata_row.get("capture_date")
    if pd.isna(store_id) or pd.isna(capture_date):
        return f"UNKNOWN_{stem}"
    return f"{store_id}_{capture_date}"


def split_groups(
    paths: list[Path], groups: list[str], test_size: float, val_size: float, seed: int
) -> tuple[list[Path], list[Path], list[Path]]:
    indices = list(range(len(paths)))

    try:
        test_splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_val_idx, test_idx = next(test_splitter.split(indices, groups=groups))
    except ValueError:
        print("WARNING: not enough groups to carve out a test split — leaving test empty.", file=sys.stderr)
        train_val_idx, test_idx = indices, []

    train_val_groups = [groups[i] for i in train_val_idx]
    relative_val_size = val_size / (1 - test_size) if test_size < 1 else 0.0

    try:
        if relative_val_size <= 0:
            raise ValueError("relative val size not positive")
        val_splitter = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed)
        train_idx_rel, val_idx_rel = next(val_splitter.split(train_val_idx, groups=train_val_groups))
        train_idx = [train_val_idx[i] for i in train_idx_rel]
        val_idx = [train_val_idx[i] for i in val_idx_rel]
    except ValueError:
        print("WARNING: not enough groups to carve out a val split — leaving val empty.", file=sys.stderr)
        train_idx, val_idx = list(train_val_idx), []

    train = [paths[i] for i in train_idx]
    val = [paths[i] for i in val_idx]
    test = [paths[i] for i in test_idx]
    return train, val, test


def write_split_file(paths: list[Path], out_path: Path, repo_root: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        for path in paths:
            try:
                relative = path.resolve().relative_to(repo_root.resolve())
            except ValueError:
                relative = path
            file.write(f"{relative.as_posix()}\n")


def main() -> None:
    args = parse_args()

    if args.test_size + args.val_size >= 1.0:
        raise ValueError(
            f"--test-size + --val-size must be < 1.0 (got {args.test_size} + {args.val_size})"
        )

    repo_root = Path.cwd()
    images = list_images(args.images)
    if not images:
        print(f"WARNING: no images found under {args.images} — writing empty split files.", file=sys.stderr)
        for name in ("train.txt", "val.txt", "test.txt"):
            write_split_file([], args.output / name, repo_root)
        return

    metadata = load_metadata(args.metadata)
    if not args.metadata.exists() or metadata.empty:
        print(
            f"WARNING: metadata not found or empty at {args.metadata} — falling back to ungrouped "
            "per-image split; near-duplicate leakage across train/val/test is NOT guaranteed to be prevented.",
            file=sys.stderr,
        )
    metadata_by_name = index_metadata_by_image_name(metadata)
    if not metadata.empty and not metadata_by_name:
        print(
            f"WARNING: {len(metadata)} metadata row(s) loaded from {args.metadata} but none matched any "
            f"filename under {args.images} — check that --metadata points at normalize_photos_summary.csv "
            "(keyed by normalized_name) or that --images uses the same file names as photos.csv.",
            file=sys.stderr,
        )

    groups = [build_group_key(path.stem, metadata_by_name.get(path.name)) for path in images]

    train, val, test = split_groups(images, groups, args.test_size, args.val_size, args.seed)

    write_split_file(train, args.output / "train.txt", repo_root)
    write_split_file(val, args.output / "val.txt", repo_root)
    write_split_file(test, args.output / "test.txt", repo_root)

    print(f"train: {len(train)}  val: {len(val)}  test: {len(test)}  (groups: {len(set(groups))})")
    print(f"Splits written to {args.output}")


if __name__ == "__main__":
    main()
