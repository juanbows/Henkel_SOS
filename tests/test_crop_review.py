import pandas as pd

from facings.app.crop_review import build_queue, sku_label


def _catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"sku_id": "AFIX_PL285", "brand": "Afix", "product_name": "Pegante para todo uso"},
            {"sku_id": "999999", "brand": "Henkel", "product_name": None},
        ]
    )


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"image_id": "p1", "box_id": "0", "filename": "p1__box0.jpg", "suggested_status": "unknown", "suggested_score": 0.2},
            {"image_id": "p1", "box_id": "1", "filename": "p1__box1.jpg", "suggested_status": "predicted", "suggested_score": 0.8},
            {"image_id": "p1", "box_id": "2", "filename": "p1__box2.jpg", "suggested_status": "low_confidence", "suggested_score": 0.5},
            {"image_id": "p1", "box_id": "3", "filename": "p1__box3.jpg", "suggested_status": "predicted", "suggested_score": 0.65},
        ]
    )


def test_sku_label_includes_brand_and_product_name() -> None:
    assert sku_label("AFIX_PL285", _catalog()) == "AFIX_PL285 (Afix — Pegante para todo uso)"


def test_sku_label_falls_back_to_brand_only() -> None:
    assert sku_label("999999", _catalog()) == "999999 (Henkel)"


def test_sku_label_falls_back_to_raw_id_when_unknown() -> None:
    assert sku_label("NOT_IN_CATALOG", _catalog()) == "NOT_IN_CATALOG"


def test_build_queue_orders_predicted_before_low_confidence_before_unknown() -> None:
    manifest = _manifest()
    existing = set(manifest["filename"])
    queue = build_queue(manifest, existing, status_filter="Todos")
    assert list(queue["suggested_status"]) == ["predicted", "predicted", "low_confidence", "unknown"]


def test_build_queue_breaks_ties_by_score_descending() -> None:
    manifest = _manifest()
    existing = set(manifest["filename"])
    queue = build_queue(manifest, existing, status_filter="Todos")
    predicted_rows = queue[queue["suggested_status"] == "predicted"]
    assert list(predicted_rows["box_id"]) == ["1", "3"]


def test_build_queue_filters_to_existing_files_only() -> None:
    manifest = _manifest()
    existing = {"p1__box1.jpg"}
    queue = build_queue(manifest, existing, status_filter="Todos")
    assert list(queue["filename"]) == ["p1__box1.jpg"]


def test_build_queue_respects_status_filter() -> None:
    manifest = _manifest()
    existing = set(manifest["filename"])
    queue = build_queue(manifest, existing, status_filter="unknown")
    assert list(queue["filename"]) == ["p1__box0.jpg"]
