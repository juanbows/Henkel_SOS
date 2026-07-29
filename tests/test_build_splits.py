import sys
from pathlib import Path

import pandas as pd

from facings.data.build_splits import build_group_key, main, split_groups


def test_build_group_key_with_metadata() -> None:
    row = pd.Series({"store_id": "S1", "capture_date": "2026-07-01"})
    assert build_group_key("photo_000001", row) == "S1_2026-07-01"


def test_build_group_key_without_metadata_row() -> None:
    assert build_group_key("photo_000002", None).startswith("UNKNOWN_")


def test_build_group_key_missing_fields() -> None:
    row = pd.Series({"store_id": pd.NA, "capture_date": pd.NA})
    assert build_group_key("photo_000003", row).startswith("UNKNOWN_")


def test_split_groups_never_splits_a_group_across_sets() -> None:
    paths = [Path(f"photo_{i:03d}.jpg") for i in range(20)]
    groups = [f"group_{i % 5}" for i in range(20)]  # 5 groups, 4 photos each

    train, val, test = split_groups(paths, groups, test_size=0.2, val_size=0.2, seed=42)

    def groups_of(subset: list[Path]) -> set[str]:
        return {groups[paths.index(p)] for p in subset}

    train_groups, val_groups, test_groups = groups_of(train), groups_of(val), groups_of(test)
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    assert len(train) + len(val) + len(test) == 20


def test_split_groups_handles_single_group_without_raising() -> None:
    paths = [Path(f"photo_{i:03d}.jpg") for i in range(3)]
    groups = ["only_group"] * 3
    train, val, test = split_groups(paths, groups, test_size=0.15, val_size=0.15, seed=42)
    assert len(train) + len(val) + len(test) == 3


def test_main_falls_back_without_metadata(tmp_path, monkeypatch, capsys) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for i in range(4):
        (images_dir / f"photo_{i:03d}.jpg").write_bytes(b"fake")

    output_dir = tmp_path / "splits"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_splits.py",
            "--images", str(images_dir),
            "--metadata", str(tmp_path / "missing_photos.csv"),
            "--output", str(output_dir),
            "--test-size", "0.25",
            "--val-size", "0.25",
        ],
    )

    main()

    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert (output_dir / "train.txt").exists()
    assert (output_dir / "val.txt").exists()
    assert (output_dir / "test.txt").exists()
