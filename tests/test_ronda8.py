"""Tests for the pieces of round 8 whose failure would go unnoticed in the numbers.

Each one guards something that already went wrong once, or would silently move a
photograph across the blind test: the damaged zip, near-duplicate grouping, the dates
the temporal split is built on, the "No producto" filter, and the subscription
labeller's answer parsing.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from facings.data.extract_photo_export import extract
from facings.data.label_with_claude import box_key, labels_from
from facings.data.select_field_photos import capture_date, duplicate_groups, hamming_matrix
from facings.recognition.classify_brand import (
    NOT_PRODUCT,
    PadToSquare,
    crop_box,
    drop_duplicates,
    drop_not_products,
    duplicate_free,
    rules_for_classes,
)


class _Unseekable(io.RawIOBase):
    """zipfile writes data descriptors, as WhatsApp's exporter does, only when it cannot seek."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self.buffer += data
        return len(data)


def _jpeg(color: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(out, format="JPEG")
    return out.getvalue()


def _damaged_export(tmp_path: Path) -> Path:
    stream = _Unseekable()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(zipfile.ZipInfo("a.jpg"), _jpeg((255, 0, 0)), compress_type=zipfile.ZIP_STORED)
        archive.writestr(zipfile.ZipInfo("_chat.txt"), "hola " * 200, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("b.jpg"), _jpeg((0, 0, 255)), compress_type=zipfile.ZIP_STORED)
        archive.writestr(zipfile.ZipInfo("copia.jpg"), _jpeg((255, 0, 0)), compress_type=zipfile.ZIP_STORED)
    data = bytes(stream.buffer)
    # Break the index at the end of the file, as in the 7 GB export, whose index listed
    # 1,427 of its 2,270 entries. Dropping the end-of-central-directory record is enough
    # for zipfile to refuse the archive; the entries themselves are intact.
    path = tmp_path / "export.zip"
    path.write_bytes(data[:data.rindex(b"PK\x05\x06")])
    return path


def test_extract_recovers_photos_without_central_directory(tmp_path: Path) -> None:
    export = _damaged_export(tmp_path)
    with pytest.raises(zipfile.BadZipFile):
        zipfile.ZipFile(export)

    out = tmp_path / "out"
    out.mkdir()
    rows = {row["file_name"]: row["status"] for row in extract(export, out, {})}

    assert rows == {"a.jpg": "extracted", "_chat.txt": "skipped_not_a_photo",
                    "b.jpg": "extracted", "copia.jpg": "duplicate_of:a.jpg"}
    assert (out / "a.jpg").read_bytes() == _jpeg((255, 0, 0))
    assert not (out / "copia.jpg").exists()


def test_duplicate_groups_join_close_hashes_only() -> None:
    base = "00" * 32
    close = "07" + "00" * 31          # 3 bits away: a recompressed copy
    far = "ff" * 4 + "00" * 28        # 32 bits away: another photograph
    groups = duplicate_groups(hamming_matrix([base, close, far]))
    assert groups[0] == groups[1] != groups[2]


@pytest.mark.parametrize("row, expected", [
    ({"exif_datetime": "2026:10:21 09:15:00", "file_name": "00000001-PHOTO-2026-09-01-10-00-00.jpg"}, "2026-10-21"),
    # No EXIF: the date comes from the name, past the message number prefix.
    ({"exif_datetime": "", "file_name": "00002026-PHOTO-2026-09-01-10-00-00.jpg"}, "2026-09-01"),
    ({"exif_datetime": "", "file_name": "IMG_20260808_150943.jpg"}, "2026-08-08"),
    ({"exif_datetime": "", "file_name": "foto.jpg"}, None),
])
def test_capture_date(row: dict, expected: str | None) -> None:
    assert capture_date(pd.Series(row)) == expected


def test_crop_box_never_returns_an_empty_crop() -> None:
    image = Image.new("RGB", (100, 50))
    # A zero-width box on the right edge: this used to turn an upload into a 500.
    crop = crop_box(image, cx=1.0, cy=0.5, w=0.0, h=0.2)
    assert crop.width >= 1 and crop.height >= 1


def test_pad_to_square_keeps_the_whole_tube() -> None:
    padded = PadToSquare(288)(Image.new("RGB", (40, 90), (255, 255, 255)))
    assert padded.size == (288, 288)
    # The white tube spans the full height: letterboxed, nothing cropped off.
    column = [padded.getpixel((144, y)) for y in range(288)]
    assert all(pixel == (255, 255, 255) for pixel in column)


def _inference(confidences: list[float]) -> dict:
    return {
        "detections": [{"id": i, "confidence": c} for i, c in enumerate(confidences)],
        "results": {"total_products_detected": len(confidences)},
        "run_metadata": {"inference_params": {}},
    }


def test_drop_not_products_removes_and_renumbers() -> None:
    inference = _inference([0.9, 0.8, 0.7])
    results = [
        {"brand": "Henkel", "probabilities": {NOT_PRODUCT: 0.05}},
        {"brand": "Henkel", "probabilities": {NOT_PRODUCT: 0.45}},  # over the 0.3 threshold
        {"brand": "Afix", "probabilities": {NOT_PRODUCT: 0.10}},
    ]
    kept = drop_not_products(inference, results)

    assert [r["brand"] for r in kept] == ["Henkel", "Afix"]
    assert [d["id"] for d in inference["detections"]] == [0, 1]
    assert inference["results"]["total_products_detected"] == 2
    assert inference["run_metadata"]["inference_params"]["filtered_not_product"] == 1


def test_old_classifier_passes_through_untouched() -> None:
    inference = _inference([0.9])
    results = [{"brand": "Sika"}]  # no "No producto" probability at all
    assert drop_not_products(inference, results) is results
    assert rules_for_classes(["Afix", "Henkel"]) == {}
    assert rules_for_classes(["Afix", NOT_PRODUCT]) == {"drop_aspect": 0.0, "drop_conf": 0.0}


def test_labels_from_structured_output_and_plain_text() -> None:
    answer = {"labels": [{"n": 0, "label": "Topex", "certeza": "alta"}]}
    assert labels_from({"structured_output": answer})[0]["label"] == "Topex"
    assert labels_from({"result": '{"labels": [{"n": 1, "label": "Sika", "certeza": "baja"}]}'})[1]["certeza"] == "baja"
    assert labels_from({"result": "You've hit your limit"}) is None


def test_box_key_is_stable() -> None:
    row = pd.Series({"image_id": "photo_000001", "x1": 0.1, "y1": 0.2, "x2": 0.30000001, "y2": 0.4})
    assert box_key(row) == "photo_000001_0.10000_0.20000_0.30000_0.40000"


def _inference_with_boxes(boxes: list[tuple[float, float, float, float, float]]) -> dict:
    """boxes: (x1, y1, x2, y2, confidence), normalized."""
    detections = [{"id": i, "confidence": c, "bbox_normalized_cxcywh": [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]}
                  for i, (x1, y1, x2, y2, c) in enumerate(boxes)]
    return {"detections": detections, "results": {"total_products_detected": len(boxes)},
            "run_metadata": {"inference_params": {}}}


def test_drop_duplicates_keeps_one_box_per_product() -> None:
    inference = _inference_with_boxes([
        (0.10, 0.10, 0.20, 0.50, 0.90),  # a whole tube
        (0.10, 0.10, 0.20, 0.20, 0.95),  # its cap: more confident, but a part of the tube
        (0.11, 0.30, 0.19, 0.50, 0.80),  # its lower half
        (0.30, 0.10, 0.40, 0.50, 0.85),  # the next tube on the shelf
    ])
    results = [{"brand": b} for b in ("Henkel", "Henkel", "Henkel", "Sika")]
    kept = drop_duplicates(inference, results)
    # Cap and half go even though the cap is the surest box; the neighbour is untouched.
    assert [r["brand"] for r in kept] == ["Henkel", "Sika"]
    assert inference["run_metadata"]["inference_params"]["filtered_duplicates"] == 2
    assert [d["id"] for d in inference["detections"]] == [0, 1]


def test_a_box_spanning_two_products_gives_way_to_them() -> None:
    boxes = np.array([
        [0.10, 0.10, 0.40, 0.50],  # one box over two tubes
        [0.10, 0.10, 0.24, 0.50],  # left tube, full height
        [0.26, 0.10, 0.40, 0.50],  # right tube, full height
    ])
    assert duplicate_free(boxes, np.array([0.9, 0.8, 0.8])) == [1, 2]


def test_duplicate_free_drops_heavy_overlap() -> None:
    boxes = np.array([[0.0, 0.0, 1.0, 1.0], [0.05, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
    assert duplicate_free(boxes, np.array([0.9, 0.8, 0.7])) == [0, 2]
