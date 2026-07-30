import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from facings.data.build_gallery import build_gallery_rows, iter_sku_folders, load_skus, main


def _make_image(path: Path, color=(10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path)


def test_iter_sku_folders_groups_by_subfolder(tmp_path) -> None:
    root = tmp_path / "packshots"
    _make_image(root / "SKU_A" / "front.jpg")
    _make_image(root / "SKU_A" / "back.jpg")
    _make_image(root / "SKU_B" / "front.png")
    (root / "SKU_C").mkdir()  # empty folder, no images

    result = iter_sku_folders(root)

    assert set(result.keys()) == {"SKU_A", "SKU_B"}
    assert len(result["SKU_A"]) == 2
    assert len(result["SKU_B"]) == 1


def test_iter_sku_folders_missing_root_returns_empty(tmp_path) -> None:
    assert iter_sku_folders(tmp_path / "does_not_exist") == {}


def test_build_gallery_rows_excludes_unknown_and_inactive_skus(tmp_path) -> None:
    skus = pd.DataFrame(
        [
            {"sku_id": "SKU_A", "brand": "Sika", "line": "", "product_name": "P1", "status": "active"},
            {"sku_id": "SKU_B", "brand": "Sista", "line": "", "product_name": "P2", "status": "discontinued"},
        ]
    )
    packshots = {
        "SKU_A": [Path("a1.jpg"), Path("a2.jpg")],
        "SKU_B": [Path("b1.jpg")],
        "SKU_UNKNOWN": [Path("u1.jpg")],
    }
    # Use real tiny files so shutil.copy2 succeeds.
    for sku_id, paths in packshots.items():
        for p in paths:
            real_path = tmp_path / "src" / sku_id / p.name
            _make_image(real_path)
            packshots[sku_id][packshots[sku_id].index(p)] = real_path

    output_images_dir = tmp_path / "out" / "images"
    rows, skip_counts = build_gallery_rows(skus, packshots, {}, output_images_dir)

    assert len(rows) == 2  # only SKU_A's two images
    assert all(row["sku_id"] == "SKU_A" for row in rows)
    assert skip_counts["inactive_sku"] == 1
    assert skip_counts["unknown_sku"] == 1
    for row in rows:
        assert Path(row["image_path"]).exists()


def test_load_skus_missing_file_returns_empty_frame(tmp_path) -> None:
    df = load_skus(tmp_path / "missing.csv")
    assert df.empty
    assert "sku_id" in df.columns


def test_main_handles_empty_input_without_crashing(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_gallery.py",
            "--packshots", str(tmp_path / "no_packshots"),
            "--validated-crops", str(tmp_path / "no_crops"),
            "--skus", str(tmp_path / "no_skus.csv"),
            "--output", str(tmp_path / "gallery"),
            "--report", str(tmp_path / "report.csv"),
        ],
    )

    main()

    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    gallery_csv = tmp_path / "gallery" / "gallery.csv"
    assert gallery_csv.exists()
    assert pd.read_csv(gallery_csv).empty
