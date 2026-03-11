from dataclasses import dataclass
from typing import Any


@dataclass
class DataQualityResult:
    is_valid: bool
    warnings: list[str]
    errors: list[str]


class DataQualityValidator:
    def __init__(self, training_stats: dict[str, Any] | None = None) -> None:
        self.training_stats = training_stats or {}

    def validate(self, payload: dict[str, Any]) -> DataQualityResult:
        warnings: list[str] = []
        errors: list[str] = []

        required = [
            "age",
            "salt_intake",
            "stress_score",
            "bp_history",
            "sleep_duration",
            "bmi",
            "family_history",
            "exercise_level",
            "smoking_status",
        ]
        for field in required:
            if field not in payload or payload[field] is None or str(payload[field]).strip() == "":
                errors.append(f"Campo requerido ausente: {field}")

        age = payload.get("age", 0)
        bmi = payload.get("bmi", 0)
        stress_score = payload.get("stress_score", 0)
        sleep_duration = payload.get("sleep_duration", 0)
        salt_intake = payload.get("salt_intake", 0)

        if age > 95:
            warnings.append("Edad muy alta; verificar dato")
        if bmi > 45:
            warnings.append("BMI extremo detectado")
        if stress_score >= 9 and sleep_duration < 4:
            warnings.append("Estrés extremo con muy poco sueño")
        if salt_intake > 20:
            warnings.append("Ingesta de sal extremadamente alta")

        for feature, stat in self.training_stats.items():
            value = payload.get(feature)
            if value is None or not isinstance(value, (int, float)):
                continue
            std = float(stat.get("std", 0.0))
            mean = float(stat.get("mean", 0.0))
            if std > 0 and abs(value - mean) > (4 * std):
                warnings.append(
                    f"{feature} está fuera de distribución (>|4σ| respecto a entrenamiento)"
                )

        return DataQualityResult(
            is_valid=len(errors) == 0,
            warnings=warnings,
            errors=errors,
        )
