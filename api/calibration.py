from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence
from uuid import uuid4

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FEATURE_COUNT = 11
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
BASELINES_DIR = DATA_DIR / "baselines"
LOGS_DIR = DATA_DIR / "logs"

# Tune against your real ESP32 noise floor (match ACC scale: ~0.14–0.42 vs 9.81 m/s^2)
MAX_STILL_GYRO = 0.08
MIN_FIST_SPAN = 15.0
MIN_TILT_MOTION = 0.25
MAX_FLEX_DRIFT = 25.0
MAX_ACCEL_DRIFT = 0.45

CalibrationMode = Literal["set_baseline", "compare_to_baseline"]
StepName = Literal["flat_orientation", "closed_fist", "wrist_tilt"]

router = APIRouter(prefix="/calibrate", tags=["calibration"])


def validate_frame_11(frame: Sequence[float], label: str = "frame") -> list[float]:
    if len(frame) != FEATURE_COUNT:
        raise ValueError(f"{label} must contain exactly {FEATURE_COUNT} floats, got {len(frame)}")
    cleaned: list[float] = []
    for idx, value in enumerate(frame):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label}[{idx}] must be numeric")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{label}[{idx}] must be finite (no NaN/Inf)")
        cleaned.append(fval)
    return cleaned


def validate_step_frames(frames: list[list[float]], step_name: str, min_samples: int = 5) -> list[list[float]]:
    if len(frames) < min_samples:
        raise ValueError(f"{step_name} requires at least {min_samples} samples, got {len(frames)}")
    return [validate_frame_11(row, f"{step_name}[{i}]") for i, row in enumerate(frames)]


class CalibrationVerifyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    device_id: str = Field(min_length=1, max_length=64)
    mode: CalibrationMode = "compare_to_baseline"
    baseline_id: str | None = Field(default=None, max_length=64)

    flat_orientation: list[list[float]]
    closed_fist: list[list[float]]
    wrist_tilt: list[list[float]]

    flat_duration_sec: float = Field(default=6.0, ge=1.0, le=30.0)
    fist_duration_sec: float = Field(default=4.0, ge=1.0, le=30.0)
    tilt_duration_sec: float = Field(default=4.0, ge=1.0, le=30.0)

    @field_validator("flat_orientation")
    @classmethod
    def check_flat(cls, v: list[list[float]]) -> list[list[float]]:
        return validate_step_frames(v, "flat_orientation", min_samples=5)

    @field_validator("closed_fist")
    @classmethod
    def check_fist(cls, v: list[list[float]]) -> list[list[float]]:
        return validate_step_frames(v, "closed_fist", min_samples=5)

    @field_validator("wrist_tilt")
    @classmethod
    def check_tilt(cls, v: list[list[float]]) -> list[list[float]]:
        return validate_step_frames(v, "wrist_tilt", min_samples=5)

    @model_validator(mode="after")
    def check_baseline_requirement(self) -> "CalibrationVerifyRequest":
        if self.mode == "compare_to_baseline" and not self.baseline_id:
            raise ValueError("baseline_id is required when mode is 'compare_to_baseline'")
        return self


class StepSummary(BaseModel):
    flex_mean: list[float]
    accel_mean: list[float]
    gyro_max_abs: float
    flex_span: list[float] | None = None
    motion_peak: float | None = None


class CalibrationVerifyResponse(BaseModel):
    status: Literal["accepted", "recalibrate"]
    mode: CalibrationMode
    calibration_id: str
    baseline_id: str
    failed_step: StepName | None = None
    reasons: list[str] = Field(default_factory=list)
    recommended_action: str
    drift_metrics: dict[str, float] = Field(default_factory=dict)
    summaries: dict[StepName, StepSummary]


def _mean_vec(rows: list[list[float]], start: int, end: int) -> list[float]:
    return [statistics.fmean(r[i] for r in rows) for i in range(start, end)]


def _max_abs_gyro(rows: list[list[float]]) -> float:
    return max(abs(r[i]) for r in rows for i in (8, 9, 10))


def _l2_diff(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _summarize_steps(req: CalibrationVerifyRequest) -> dict[StepName, StepSummary]:
    flat_flex = _mean_vec(req.flat_orientation, 0, 5)
    flat_accel = _mean_vec(req.flat_orientation, 5, 8)
    flat_gyro_max = _max_abs_gyro(req.flat_orientation)

    fist_flex = _mean_vec(req.closed_fist, 0, 5)
    fist_accel = _mean_vec(req.closed_fist, 5, 8)
    fist_gyro_max = _max_abs_gyro(req.closed_fist)
    fist_span = [abs(fist_flex[i] - flat_flex[i]) for i in range(5)]

    tilt_flex = _mean_vec(req.wrist_tilt, 0, 5)
    tilt_accel = _mean_vec(req.wrist_tilt, 5, 8)
    tilt_gyro_peak = _max_abs_gyro(req.wrist_tilt)
    tilt_accel_delta = _l2_diff(tilt_accel, flat_accel)

    return {
        "flat_orientation": StepSummary(
            flex_mean=flat_flex,
            accel_mean=flat_accel,
            gyro_max_abs=flat_gyro_max,
        ),
        "closed_fist": StepSummary(
            flex_mean=fist_flex,
            accel_mean=fist_accel,
            gyro_max_abs=fist_gyro_max,
            flex_span=fist_span,
        ),
        "wrist_tilt": StepSummary(
            flex_mean=tilt_flex,
            accel_mean=tilt_accel,
            gyro_max_abs=tilt_gyro_peak,
            motion_peak=max(tilt_gyro_peak, tilt_accel_delta),
        ),
    }


def _baseline_path(device_id: str, baseline_id: str) -> Path:
    return BASELINES_DIR / f"{device_id}__{baseline_id}.json"


def _save_baseline(device_id: str, baseline_id: str, summaries: dict[StepName, StepSummary]) -> None:
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "device_id": device_id,
        "baseline_id": baseline_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "flat_flex": summaries["flat_orientation"].flex_mean,
        "flat_accel": summaries["flat_orientation"].accel_mean,
        "fist_flex": summaries["closed_fist"].flex_mean,
    }
    _baseline_path(device_id, baseline_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_baseline(device_id: str, baseline_id: str) -> dict | None:
    path = _baseline_path(device_id, baseline_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _append_training_log(
    req: CalibrationVerifyRequest,
    calibration_id: str,
    status: str,
    reasons: list[str],
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"{req.device_id}_calibration.jsonl"
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "calibration_id": calibration_id,
        "baseline_id": req.baseline_id,
        "mode": req.mode,
        "status": status,
        "training_eligible": status == "accepted",
        "reasons": reasons,
        "raw": {
            "flat_orientation": req.flat_orientation,
            "closed_fist": req.closed_fist,
            "wrist_tilt": req.wrist_tilt,
        },
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@router.post("/verify", response_model=CalibrationVerifyResponse)
def post_calibrate_verify(payload: CalibrationVerifyRequest) -> CalibrationVerifyResponse:
    calibration_id = f"cal_{uuid4().hex[:10]}"
    summaries = _summarize_steps(payload)
    reasons: list[str] = []
    failed_step: StepName | None = None
    drift_metrics: dict[str, float] = {}

    flat = summaries["flat_orientation"]
    if flat.gyro_max_abs > MAX_STILL_GYRO:
        failed_step = "flat_orientation"
        reasons.append(f"gyro_motion_during_flat ({flat.gyro_max_abs:.3f} > {MAX_STILL_GYRO})")

    fist = summaries["closed_fist"]
    if failed_step is None:
        if fist.gyro_max_abs > MAX_STILL_GYRO:
            failed_step = "closed_fist"
            reasons.append(f"gyro_motion_during_fist ({fist.gyro_max_abs:.3f} > {MAX_STILL_GYRO})")
        elif fist.flex_span is None or min(fist.flex_span) < MIN_FIST_SPAN:
            failed_step = "closed_fist"
            reasons.append("flex_span_too_narrow_on_fist")

    tilt = summaries["wrist_tilt"]
    if failed_step is None and (tilt.motion_peak or 0.0) < MIN_TILT_MOTION:
        failed_step = "wrist_tilt"
        reasons.append("insufficient_wrist_motion_detected")

    baseline_id = payload.baseline_id or f"base_{uuid4().hex[:8]}"

    if failed_step is None:
        if payload.mode == "set_baseline":
            _save_baseline(payload.device_id, baseline_id, summaries)
        else:
            baseline = _load_baseline(payload.device_id, baseline_id)
            if baseline is None:
                failed_step = "flat_orientation"
                reasons.append("baseline_not_found_on_server")
            else:
                flex_drift = _l2_diff(flat.flex_mean, baseline["flat_flex"])
                accel_drift = _l2_diff(flat.accel_mean, baseline["flat_accel"])
                drift_metrics = {"flex_l2_drift": flex_drift, "accel_l2_drift": accel_drift}
                if accel_drift > MAX_ACCEL_DRIFT:
                    failed_step = "flat_orientation"
                    reasons.append(f"orientation_drift_too_high ({accel_drift:.3f} > {MAX_ACCEL_DRIFT})")
                elif flex_drift > MAX_FLEX_DRIFT:
                    failed_step = "closed_fist"
                    reasons.append(f"flex_drift_too_high ({flex_drift:.3f} > {MAX_FLEX_DRIFT})")

    status: Literal["accepted", "recalibrate"] = "accepted" if failed_step is None else "recalibrate"
    recommended_action = (
        "Calibration verified and ready."
        if status == "accepted"
        else f"Retry {failed_step} while keeping the glove steady as instructed."
    )

    _append_training_log(payload, calibration_id, status, reasons)

    return CalibrationVerifyResponse(
        status=status,
        mode=payload.mode,
        calibration_id=calibration_id,
        baseline_id=baseline_id,
        failed_step=failed_step,
        reasons=reasons,
        recommended_action=recommended_action,
        drift_metrics=drift_metrics,
        summaries=summaries,
    )