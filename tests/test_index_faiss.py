import json

import faiss
import numpy as np
import pandas as pd

from facings.recognition.index_faiss import build_faiss_index, save_outputs


def _normalized_random_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.random((n, dim)).astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def test_build_faiss_index_self_match() -> None:
    embeddings = _normalized_random_vectors(5, 8)
    index = build_faiss_index(embeddings)

    assert index.ntotal == 5

    scores, ids = index.search(embeddings, 1)
    assert list(ids[:, 0]) == list(range(5))
    assert np.allclose(scores[:, 0], 1.0, atol=1e-4)


def test_build_faiss_index_empty() -> None:
    embeddings = np.zeros((0, 8), dtype="float32")
    index = build_faiss_index(embeddings)
    assert index.ntotal == 0


def test_save_outputs_round_trip(tmp_path) -> None:
    embeddings = _normalized_random_vectors(3, 4)
    index = build_faiss_index(embeddings)
    kept_df = pd.DataFrame(
        {
            "image_id": ["img_1", "img_2", "img_3"],
            "sku_id": ["SKU_A", "SKU_B", "SKU_C"],
            "brand": ["Sika", "Sista", "Afix"],
        }
    )

    output_dir = tmp_path / "gallery"
    save_outputs(index, kept_df, embeddings, output_dir, "fake_backbone", None, 224, 4)

    assert (output_dir / "faiss.index").exists()
    assert (output_dir / "embeddings.parquet").exists()

    reloaded_index = faiss.read_index(str(output_dir / "faiss.index"))
    assert reloaded_index.ntotal == 3

    embeddings_df = pd.read_parquet(output_dir / "embeddings.parquet")
    assert list(embeddings_df["sku_id"]) == ["SKU_A", "SKU_B", "SKU_C"]
    assert len(embeddings_df["embedding"].iloc[0]) == 4

    meta = json.loads((output_dir / "index_meta.json").read_text())
    assert meta["backbone"] == "fake_backbone"
    assert meta["num_vectors"] == 3
    assert meta["embedding_dim"] == 4
