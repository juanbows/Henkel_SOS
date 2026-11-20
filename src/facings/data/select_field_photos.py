"""Choose which field photographs enter the dataset, and which split each belongs to.

Two decisions that have to be made together, because both are about leakage.

**Near-duplicates.** Distances between perceptual hashes come in two clean groups:
copies sit at 6 bits or less, distinct photographs at 14 or more, nothing in
between. So the 10-bit cut is not a tuning choice. Inside a group of copies the
sharpest full-resolution file survives, which is what makes the WhatsApp-compressed
twin of an original drop out instead of the original.

**Splits by time, not at random.** The old split gave every photograph its own
group, so two shots of one gondola could land on both sides of it and the validation
score partly measured memory. Here a whole day moves together, and the most recent
days are held out as the test set: that is the question the model actually faces in
use, shelves and weeks it has never seen.

Photographs already in data/splits/{val,test}.txt keep those splits. The reviewed
boxes that grade the detector live there, and a photograph in training cannot grade
the model that trained on it. New photographs that are near-duplicates of those are
dropped for the same reason.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

DUPLICATE_BITS = 10
NAME_DATE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("runs/reports/field_photo_index.csv"))
    parser.add_argument("--new-root", type=str, default="data/raw/registro_fotografico")
    parser.add_argument("--legacy-splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--test-from", type=str, default="2026-10-20", help="First capture date of the temporal test set.")
    parser.add_argument("--late-train-from", type=str, default=None,
                        help="Days from this date on go back to training. For photographs that arrive after the "
                        "test window closed: the blind test is fixed, and these are the newest shelves there are.")
    parser.add_argument("--val-fraction", type=float, default=0.10, help="Share of the remaining days held out for early stopping.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/reports/field_photo_selection.csv"))
    return parser.parse_args()


def capture_date(row: pd.Series) -> str | None:
    value = str(row.get("exif_datetime", ""))
    if len(value) >= 10 and value[:4].startswith("20"):
        return value[:10].replace(":", "-")
    # The message number prefix of an export is not a date: only look past it.
    stem = row["file_name"].split("-", 1)[-1]
    match = NAME_DATE.search(stem)
    return "-".join(match.groups()) if match else None


def hamming_matrix(hashes: list[str]) -> np.ndarray:
    packed = np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hashes])
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    ones = bits.sum(axis=1)
    return (ones[:, None] + ones[None, :] - 2 * bits @ bits.T).astype(np.int16)


def duplicate_groups(distances: np.ndarray) -> np.ndarray:
    parent = np.arange(len(distances))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(*np.where(np.triu(distances <= DUPLICATE_BITS, k=1))):
        parent[find(int(a))] = find(int(b))
    return np.array([find(i) for i in range(len(distances))])


def legacy_split_of(legacy_dir: Path) -> dict[str, str]:
    split_of = {}
    for split in ("train", "val", "test"):
        path = legacy_dir / f"{split}.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8").split():
                split_of[Path(line).stem] = split
    return split_of


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.index, dtype={"dhash": str})
    frame = frame[frame["dhash"].notna()].reset_index(drop=True)
    frame["is_new"] = frame["path"].str.contains(args.new_root, regex=False)
    frame["capture_date"] = frame.apply(capture_date, axis=1)
    frame["side"] = frame[["width", "height"]].max(axis=1)

    legacy_split = legacy_split_of(args.legacy_splits)
    frame["legacy_split"] = [legacy_split.get(Path(n).stem, "") if not new else ""
                             for n, new in zip(frame["file_name"], frame["is_new"])]

    frame["dup_group"] = duplicate_groups(hamming_matrix(frame["dhash"].tolist()))
    frame["status"] = "keep"
    for _, group in frame.groupby("dup_group"):
        if len(group) == 1:
            continue
        old = group[~group["is_new"]]
        if len(old):
            # A photograph the project already holds wins: its name and labels exist.
            frame.loc[group[group["is_new"]].index, "status"] = "duplicate_of_existing"
            continue
        best = group.sort_values(["side", "sharpness"], ascending=False).index[0]
        frame.loc[group.index.drop(best), "status"] = "duplicate_within_export"

    frame["split"] = ""
    legacy = ~frame["is_new"]
    frame.loc[legacy, "split"] = frame.loc[legacy, "legacy_split"].replace("", "train")

    candidates = frame[frame["is_new"] & (frame["status"] == "keep")]
    undated = candidates[candidates["capture_date"].isna()].index
    frame.loc[undated, "status"] = "no_capture_date"

    dated = candidates[candidates["capture_date"].notna()]
    days = sorted(dated["capture_date"].unique())
    late_days = {d for d in days if args.late_train_from and d >= args.late_train_from}
    test_days = {d for d in days if d >= args.test_from} - late_days
    # Late days stay out of the validation draw, so adding them never moves an earlier photo.
    pool = [d for d in days if d not in test_days and d not in late_days]
    rng = np.random.default_rng(args.seed)
    val_days = set(rng.choice(pool, size=max(1, round(len(pool) * args.val_fraction)), replace=False).tolist())
    for index, day in dated["capture_date"].items():
        frame.loc[index, "split"] = ("test_time" if day in test_days else "val_new" if day in val_days else "train")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame[["path", "file_name", "is_new", "capture_date", "model", "side", "sharpness", "status", "split",
           "legacy_split", "dup_group"]].to_csv(args.output, index=False)

    new = frame[frame["is_new"]]
    print(new["status"].value_counts().to_string())
    kept = new[new["status"] == "keep"]
    print(kept.groupby("split").agg(fotos=("path", "size"), dias=("capture_date", "nunique"),
                                    celulares=("model", "nunique")).to_string())
    print(f"test_time desde {args.test_from}: {sorted(test_days)[:2]} ... {sorted(test_days)[-1:]}")
    print(f"val_new, dias: {sorted(val_days)}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
