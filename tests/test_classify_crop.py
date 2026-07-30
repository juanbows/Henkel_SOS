from pathlib import Path

import numpy as np
import pandas as pd

from facings.recognition.classify_crop import OUTPUT_COLUMNS, classify_batch, parse_crop_filename
from facings.recognition.index_faiss import build_faiss_index


def _normalized_random_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.random((n, dim)).astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def test_classify_batch_output_schema() -> None:
    gallery_embeddings = _normalized_random_vectors(3, 4)
    index = build_faiss_index(gallery_embeddings)
    gallery_lookup = pd.DataFrame({"image_id": ["g1", "g2", "g3"], "sku_id": ["SKU_A", "SKU_B", "SKU_C"], "brand": ["X", "Y", "Z"]})

    query = gallery_embeddings[:1]  # query with the exact first gallery vector
    results = classify_batch(index, gallery_lookup, query, low_thr=0.6, unk_thr=0.4)

    assert len(results) == 1
    row = results[0]
    assert set(row.keys()) == set(OUTPUT_COLUMNS) - {"image_id", "box_id"}
    assert row["sku_top1"] == "SKU_A"
    assert row["score_top1"] > 0.99
    assert row["status"] == "predicted"


def test_classify_batch_leaves_missing_neighbors_blank_not_wrong_row() -> None:
    # Gallery of only 2 items but we ask classify_batch to fill top-3 -> the third
    # slot must be blank, never silently populated via negative indexing.
    gallery_embeddings = _normalized_random_vectors(2, 4)
    index = build_faiss_index(gallery_embeddings)
    gallery_lookup = pd.DataFrame({"image_id": ["g1", "g2"], "sku_id": ["SKU_A", "SKU_B"], "brand": ["X", "Y"]})

    query = gallery_embeddings[:1]
    results = classify_batch(index, gallery_lookup, query, low_thr=0.6, unk_thr=0.4)

    row = results[0]
    assert row["sku_top1"] == "SKU_A"
    assert row["sku_top3"] is None
    assert row["score_top3"] is None
    # Must NOT silently reuse the last gallery row (SKU_B) for the missing slot.
    assert row["sku_top3"] != "SKU_B"


def test_classify_batch_empty_index_marks_unknown() -> None:
    index = build_faiss_index(np.zeros((0, 4), dtype="float32"))
    gallery_lookup = pd.DataFrame(columns=["image_id", "sku_id", "brand"])
    query = _normalized_random_vectors(2, 4)

    results = classify_batch(index, gallery_lookup, query, low_thr=0.6, unk_thr=0.4)

    assert len(results) == 2
    for row in results:
        assert row["status"] == "unknown"
        assert row["sku_top1"] is None


def test_classify_batch_status_thresholds() -> None:
    # 4D gallery: only the first 3 standard basis vectors are indexed, the 4th is
    # reserved as an orthogonal "filler" direction so blended queries have a
    # precisely controllable top1 score against gallery_embeddings[0] with zero
    # leakage onto the other gallery vectors (which would otherwise become the
    # true nearest neighbor instead, as a naive 3D blend does).
    gallery_embeddings = np.eye(4, dtype="float32")[:3]
    index = build_faiss_index(gallery_embeddings)
    gallery_lookup = pd.DataFrame({"image_id": ["g1", "g2", "g3"], "sku_id": ["SKU_A", "SKU_B", "SKU_C"], "brand": ["X", "Y", "Z"]})

    def blend(score: float) -> np.ndarray:
        filler = np.array([0, 0, 0, 1], dtype="float32")  # orthogonal to all 3 gallery vectors
        vec = score * gallery_embeddings[0] + np.sqrt(max(0.0, 1 - score**2)) * filler
        return vec / np.linalg.norm(vec)

    queries = np.stack([blend(0.9), blend(0.5), blend(0.2)])
    results = classify_batch(index, gallery_lookup, queries, low_thr=0.6, unk_thr=0.4)

    assert results[0]["status"] == "predicted"
    assert results[1]["status"] == "low_confidence"
    assert results[2]["status"] == "unknown"


def test_parse_crop_filename_expected_pattern() -> None:
    image_id, box_id = parse_crop_filename(Path("photo_000012__box3.jpg"))
    assert image_id == "photo_000012"
    assert box_id == "3"


def test_parse_crop_filename_fallback_on_unexpected_name(capsys) -> None:
    image_id, box_id = parse_crop_filename(Path("random_crop_name.jpg"))
    assert image_id == "random_crop_name"
    assert box_id == "0"
    assert "WARNING" in capsys.readouterr().err
