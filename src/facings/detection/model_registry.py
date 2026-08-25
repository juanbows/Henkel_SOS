"""Track trained detector models and decide when a new one replaces the active one.

Local-first: the weights themselves only ever live on this machine's disk
(runs/detect/.../best.pt is never uploaded anywhere), so "which model does the
API serve" is a local-file concern, tracked in runs/detection/active_model.json,
not a Supabase one. Supabase's `model_versions` table is still written to for
every evaluated candidate (promoted or not) — it's the durable metrics log that
replaces MLflow, which never produced output in this project.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[3]
ACTIVE_MODEL_POINTER = REPO_ROOT / "runs/detection/active_model.json"

# Used only if active_model.json doesn't exist yet (fresh checkout / first run).
FALLBACK_WEIGHTS = {
    "detector": REPO_ROOT / "runs/detect/runs/detection/yolo11s_producto_bootstrap_round3/weights/best.pt",
}

# Set below the smallest real mAP50-95 gain observed in this project's own
# history (round2 -> round3, +16 photos, ~+0.03) so genuine-but-small
# improvements still promote, while noise-level differences (round3 -> round4,
# same data, ~-0.004) correctly do not.
PROMOTION_MIN_MAP50_95_DELTA = 0.01

# A candidate that improves mAP50-95 but whose precision drops more than this
# is rejected anyway: precision is the metric most sensitive to false-positive
# drift, which is the concrete risk of self-training on our own pseudo-labels
# (e.g. the detector reinforcing its own known false positives on posters/
# graphics instead of correcting them).
PRECISION_FLOOR_DROP = 0.03


@dataclass
class EvalResult:
    weights_path: Path
    precision: float
    recall: float
    map50: float
    map50_95: float

    def to_metrics_dict(self) -> dict:
        return {
            "precision": round(self.precision, 5),
            "recall": round(self.recall, 5),
            "map50": round(self.map50, 5),
            "map50_95": round(self.map50_95, 5),
        }


def evaluate(weights_path: Path, data_config: Path, *, imgsz: int = 1280, device: str = "0") -> EvalResult:
    """Re-run validation for `weights_path` against the CURRENT val split.

    Never compare two models' results.csv values directly: each past
    training round trained/validated against a different, growing split, so
    those numbers aren't comparable across rounds. Always re-evaluate both
    the candidate and the active model against today's data_config before
    calling should_promote().
    """
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_config), imgsz=imgsz, device=device, split="val", verbose=False)
    return EvalResult(
        weights_path=weights_path,
        precision=float(metrics.box.mp),
        recall=float(metrics.box.mr),
        map50=float(metrics.box.map50),
        map50_95=float(metrics.box.map),
    )


def should_promote(candidate: EvalResult, active: EvalResult) -> tuple[bool, str]:
    delta = candidate.map50_95 - active.map50_95
    if delta < PROMOTION_MIN_MAP50_95_DELTA:
        return False, (
            f"mAP50-95 delta {delta:+.4f} below promotion threshold "
            f"{PROMOTION_MIN_MAP50_95_DELTA} ({active.map50_95:.4f} -> {candidate.map50_95:.4f})"
        )
    precision_drop = active.precision - candidate.precision
    if precision_drop > PRECISION_FLOOR_DROP:
        return False, (
            f"precision dropped {active.precision:.4f} -> {candidate.precision:.4f} "
            f"(-{precision_drop:.4f}, exceeds {PRECISION_FLOOR_DROP} floor) -- likely false-positive "
            "drift from self-labeling; rejecting despite mAP50-95 gain"
        )
    return True, f"mAP50-95 {active.map50_95:.4f} -> {candidate.map50_95:.4f} ({delta:+.4f})"


def _read_active_pointer(model_type: str) -> dict | None:
    if not ACTIVE_MODEL_POINTER.exists():
        return None
    pointer = json.loads(ACTIVE_MODEL_POINTER.read_text(encoding="utf-8"))
    if pointer.get("model_type") != model_type:
        return None
    return pointer


def get_active_weights(model_type: str = "detector") -> Path:
    pointer = _read_active_pointer(model_type)
    if pointer is not None:
        weights_path = REPO_ROOT / pointer["weights_path"]
        if weights_path.exists():
            return weights_path

    fallback = FALLBACK_WEIGHTS.get(model_type)
    if fallback is None or not fallback.exists():
        raise FileNotFoundError(
            f"No active '{model_type}' model registered at {ACTIVE_MODEL_POINTER} "
            "and no fallback weights found."
        )
    return fallback


def get_active_round(model_type: str = "detector") -> str:
    pointer = _read_active_pointer(model_type)
    if pointer is not None:
        return pointer.get("round", "unknown")
    return "round3_yolo11s"  # matches FALLBACK_WEIGHTS, used before active_model.json exists


def current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except Exception:
        return None


def promote(
    candidate_weights: Path,
    metrics: EvalResult,
    *,
    model_type: str = "detector",
    round_name: str,
    git_commit: str | None,
    trained_on: dict | None = None,
) -> None:
    pointer = {
        "model_type": model_type,
        "round": round_name,
        "weights_path": str(candidate_weights.resolve().relative_to(REPO_ROOT)),
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics.to_metrics_dict(),
        "git_commit": git_commit,
        "trained_on": trained_on or {},
    }
    ACTIVE_MODEL_POINTER.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_MODEL_POINTER.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")


def write_model_version_row(
    client,
    *,
    model_name: str,
    model_type: str,
    version: str,
    weights_path: Path,
    metrics: EvalResult,
    git_commit: str | None,
    promoted: bool,
    rejected_reason: str | None = None,
) -> str:
    """Durable metrics log in Supabase `model_versions` -- written for every
    evaluated candidate, promoted or not. Replaces MLflow (never worked here).
    """
    metrics_payload = metrics.to_metrics_dict()
    metrics_payload["promoted"] = promoted
    if rejected_reason:
        metrics_payload["rejected_reason"] = rejected_reason

    row = client.table("model_versions").insert({
        "model_name": model_name,
        "model_type": model_type,
        "version": version,
        "git_commit": git_commit,
        "artifact_uri": str(weights_path),
        "metrics": metrics_payload,
    }).execute()
    return row.data[0]["id"]
