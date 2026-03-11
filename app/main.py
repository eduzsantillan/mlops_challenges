import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException

from app.config import get_settings
from app.model_service import FeatureBuilder, load_model_bundle
from app.monitoring import metrics_store, monitoring_middleware
from app.quality import DataQualityValidator
from app.schemas import HealthOutput, PredictionInput, PredictionOutput, QualityReport
from app.security import enforce_rate_limit

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("hypertension_api")

MODEL_BUNDLE = None
QUALITY_VALIDATOR = DataQualityValidator()
START_TIME = time.time()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global MODEL_BUNDLE
    global QUALITY_VALIDATOR

    try:
        MODEL_BUNDLE = load_model_bundle(settings.model_path, settings.model_meta_path)
        QUALITY_VALIDATOR = DataQualityValidator(MODEL_BUNDLE.training_stats)
        logger.info("Modelo cargado correctamente")
    except Exception as exc:
        MODEL_BUNDLE = None
        logger.warning("No fue posible cargar modelo al iniciar: %s", exc)
    yield


app = FastAPI(
    title="Hypertension Risk Prediction API",
    version="1.0.0",
    description="API segura para predicción de riesgo de hipertensión con validación de calidad",
    lifespan=lifespan,
)
app.middleware("http")(monitoring_middleware)


@app.get("/health", response_model=HealthOutput)
def health() -> HealthOutput:
    return HealthOutput(
        status="ok",
        model_loaded=MODEL_BUNDLE is not None,
        uptime_seconds=round(time.time() - START_TIME, 2),
        total_requests=metrics_store.request_count,
    )


@app.get("/metrics")
def metrics() -> dict:
    return metrics_store.snapshot()


@app.get("/model-info")
def model_info() -> dict:
    if MODEL_BUNDLE is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta entrenamiento primero.",
        )
    return {
        "feature_count": len(MODEL_BUNDLE.feature_columns),
        "mlflow": MODEL_BUNDLE.mlflow,
    }


@app.post("/predict", response_model=PredictionOutput, dependencies=[Depends(enforce_rate_limit)])
def predict(payload: PredictionInput) -> PredictionOutput:
    if MODEL_BUNDLE is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta entrenamiento primero.",
        )

    payload_dict = payload.model_dump()
    quality_result = QUALITY_VALIDATOR.validate(payload_dict)
    if not quality_result.is_valid:
        raise HTTPException(
            status_code=422,
            detail={
                "errors": quality_result.errors,
                "warnings": quality_result.warnings,
            },
        )

    features = FeatureBuilder.from_payload(payload_dict)

    for col in MODEL_BUNDLE.feature_columns:
        if col not in features.columns:
            features[col] = 0

    features = features[MODEL_BUNDLE.feature_columns]

    probability = float(MODEL_BUNDLE.model.predict_proba(features)[0][1])
    label = "high" if probability >= 0.5 else "low"

    monitored = {
        "salt_stress_index": float(features["salt_stress_index"].iloc[0]),
        "sleep_debt": float(features["sleep_debt"].iloc[0]),
        "unhealthy_lifestyle_score": float(features["unhealthy_lifestyle_score"].iloc[0]),
    }

    return PredictionOutput(
        risk_probability=round(probability, 4),
        risk_label=label,
        quality=QualityReport(
            is_valid=quality_result.is_valid,
            warnings=quality_result.warnings,
            errors=quality_result.errors,
        ),
        monitored_features=monitored,
    )
