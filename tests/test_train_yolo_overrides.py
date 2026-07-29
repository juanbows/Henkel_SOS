import argparse

from facings.detection.train_yolo import apply_overrides


def _args(**kwargs) -> argparse.Namespace:
    base = {"device": None, "batch": None, "imgsz": None, "epochs": None, "project": None, "name": None}
    base.update(kwargs)
    return argparse.Namespace(**base)


def test_no_overrides_leaves_config_untouched() -> None:
    config = {"model": "yolo11m.pt", "imgsz": 1280, "epochs": 120}
    result = apply_overrides(dict(config), _args())
    assert result == config


def test_only_passed_flags_override() -> None:
    config = {"model": "yolo11m.pt", "imgsz": 1280, "epochs": 120, "batch": 4}
    result = apply_overrides(dict(config), _args(device="0", batch=8))
    assert result["device"] == "0"
    assert result["batch"] == 8
    assert result["imgsz"] == 1280
    assert result["epochs"] == 120


def test_string_device_supports_multi_gpu_syntax() -> None:
    result = apply_overrides({}, _args(device="0,1"))
    assert result["device"] == "0,1"
