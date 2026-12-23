import json
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PHRASES_PATH = Path(__file__).resolve().parent / "phrases.json"

CONFIDENCE_THRESHOLD = 0.60

app = FastAPI(
    title="Sign Glove AI API",
    version="0.2.0",
    description="11-feature smart glove inference server returning English & Malayalam text.",
)

model = joblib.load(MODELS_DIR / "model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")
metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
phrases = json.loads(PHRASES_PATH.read_text(encoding="utf-8"))

EXPECTED_FEATURES = int(metadata["n_features"])


class SensorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid") #
    values: list[float] = Field( #
        ...,
        min_length=11,
        max_length=11,
        description="11 sensor values: 5 flex + 3 body accel + 3 gyro",
        examples=[
            [56.0, 6.0, -6.0, -3.0, -5.0, -0.0873, 0.0167, -0.1352, -0.0076, -0.0076, 0.0]
        ],
    )


class Candidate(BaseModel):
    sign_id: str
    confidence: float


class PredictionResponse(BaseModel):
    sign_id: str
    confidence: float
    text_en: str
    text_ml: str
    top_3: list[Candidate]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "expected_features": EXPECTED_FEATURES,
        "classes": metadata.get("classes", []),
        "threshold": CONFIDENCE_THRESHOLD,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: SensorPayload):
    if len(payload.values) != EXPECTED_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {EXPECTED_FEATURES} sensor values, got {len(payload.values)}",
        )

    arr = np.asarray(payload.values, dtype=float).reshape(1, -1)
    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=400, detail="Sensor values must be finite numbers.")

    scaled = scaler.transform(arr)
    probs = model.predict_proba(scaled)[0]
    classes = model.classes_

    order = np.argsort(probs)[::-1]
    top_3 = [
        Candidate(sign_id=str(classes[i]), confidence=round(float(probs[i]), 4))
        for i in order[:3]
    ]

    best_idx = int(order[0])
    best_conf = float(probs[best_idx])
    best_label = str(classes[best_idx])

    if best_conf < CONFIDENCE_THRESHOLD:
        return PredictionResponse(
            sign_id="UNKNOWN",
            confidence=round(best_conf, 4),
            text_en="",
            text_ml="",
            top_3=top_3,
        )

    entry = phrases.get(best_label, {"text_en": best_label, "text_ml": best_label})
    return PredictionResponse(
        sign_id=best_label,
        confidence=round(best_conf, 4),
        text_en=entry.get("text_en", best_label),
        text_ml=entry.get("text_ml", best_label),
        top_3=top_3,
    )

from fastapi import FastAPI
from api.calibration import router as calibration_router

app = FastAPI(title="Sign-Glove-AI API")
app.include_router(calibration_router)