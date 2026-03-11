from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class PredictionInput(BaseModel):
    age: int = Field(..., ge=1, le=120)
    salt_intake: float = Field(..., ge=0.0, le=30.0)
    stress_score: int = Field(..., ge=0, le=10)
    bp_history: str = Field(..., description="Normal/Elevated/Stage 1/Stage 2")
    sleep_duration: float = Field(..., ge=0.0, le=24.0)
    bmi: float = Field(..., ge=10.0, le=80.0)
    medication: Optional[str] = Field(default="")
    family_history: str = Field(..., description="Yes/No")
    exercise_level: str = Field(..., description="Low/Medium/High")
    smoking_status: str = Field(..., description="Non-Smoker/Former Smoker/Smoker")

    @model_validator(mode="after")
    def validate_logic(self) -> "PredictionInput":
        if self.stress_score >= 9 and self.sleep_duration > 9:
            raise ValueError(
                "Combinación inusual: stress_score muy alto con sleep_duration muy alto"
            )
        return self


class QualityReport(BaseModel):
    is_valid: bool
    warnings: list[str]
    errors: list[str]


class PredictionOutput(BaseModel):
    risk_probability: float
    risk_label: str
    quality: QualityReport
    monitored_features: dict[str, Any]


class HealthOutput(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    total_requests: int
