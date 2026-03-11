import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


TARGET_CANDIDATES = [
    "hypertension",
    "has_hypertension",
    "target",
    "risk",
    "label",
    "diagnosis",
]


@dataclass
class LoadedModel:
    model: Any
    feature_columns: list[str]
    training_stats: dict[str, dict[str, float]]
    mlflow: dict[str, Any]


class FeatureBuilder:
    @staticmethod
    def _to_binary_yes_no(value: Any) -> int:
        v = str(value).strip().lower()
        if v in {"yes", "y", "true", "1"}:
            return 1
        return 0

    @staticmethod
    def _bp_history_score(value: Any) -> int:
        v = str(value).strip().lower()
        mapping = {
            "normal": 0,
            "elevated": 1,
            "stage 1": 2,
            "stage1": 2,
            "stage 2": 3,
            "stage2": 3,
            "high": 3,
            "hypertension": 3,
        }
        return mapping.get(v, 0)

    @staticmethod
    def _exercise_score(value: Any) -> int:
        v = str(value).strip().lower()
        mapping = {"low": 0, "medium": 1, "high": 2}
        return mapping.get(v, 1)

    @staticmethod
    def _smoking_score(value: Any) -> int:
        v = str(value).strip().lower()
        mapping = {
            "non-smoker": 0,
            "non smoker": 0,
            "never": 0,
            "former smoker": 1,
            "former": 1,
            "smoker": 2,
            "current smoker": 2,
        }
        return mapping.get(v, 0)

    @staticmethod
    def _medication_score(value: Any) -> int:
        if value is None:
            return 0
        v = str(value).strip().lower()
        if v in {"nan", "none", "", "unknown"}:
            return 0
        return 1

    @classmethod
    def _build_feature_dict(cls, row: dict[str, Any]) -> dict[str, float]:
        age = float(row["age"])
        salt_intake = float(row["salt_intake"])
        stress_score = float(row["stress_score"])
        sleep_duration = float(row["sleep_duration"])
        bmi = float(row["bmi"])

        bp_history_score = cls._bp_history_score(row.get("bp_history"))
        family_history_flag = cls._to_binary_yes_no(row.get("family_history"))
        exercise_score = cls._exercise_score(row.get("exercise_level"))
        smoking_score = cls._smoking_score(row.get("smoking_status"))
        medication_score = cls._medication_score(row.get("medication"))

        sleep_debt = max(0.0, 7.0 - sleep_duration)
        unhealthy_lifestyle_score = smoking_score + (2 - exercise_score)

        return {
            "age": age,
            "salt_intake": salt_intake,
            "stress_score": stress_score,
            "sleep_duration": sleep_duration,
            "bmi": bmi,
            "bp_history_score": float(bp_history_score),
            "family_history_flag": float(family_history_flag),
            "exercise_score": float(exercise_score),
            "smoking_score": float(smoking_score),
            "medication_score": float(medication_score),
            # Features adicionales para mejorar predicción
            "salt_stress_index": salt_intake * stress_score,
            "bmi_age_interaction": bmi * age,
            "sleep_debt": sleep_debt,
            "stress_sleep_ratio": stress_score / max(sleep_duration, 1.0),
            "history_family_combo": float(bp_history_score * family_history_flag),
            "unhealthy_lifestyle_score": float(unhealthy_lifestyle_score),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> pd.DataFrame:
        feats = cls._build_feature_dict(payload)
        return pd.DataFrame([feats])

    @classmethod
    def from_training_df(cls, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        lower = {c.lower(): c for c in data.columns}
        rename_map = {}

        alias = {
            "age": ["age"],
            "salt_intake": ["salt_intake", "salt"],
            "stress_score": ["stress_score", "stress"],
            "bp_history": ["bp_history", "blood_pressure_history"],
            "sleep_duration": ["sleep_duration", "sleep"],
            "bmi": ["bmi", "body_mass_index"],
            "medication": ["medication", "medications"],
            "family_history": ["family_history", "family_history_of_hypertension"],
            "exercise_level": ["exercise_level", "exercise"],
            "smoking_status": ["smoking_status", "smoking"],
        }

        for target_col, names in alias.items():
            for candidate in names:
                source = lower.get(candidate)
                if source:
                    rename_map[source] = target_col
                    break

        data = data.rename(columns=rename_map)

        base_required = [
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
        missing_required = [c for c in base_required if c not in data.columns]
        if missing_required:
            raise ValueError(
                f"Dataset no contiene columnas necesarias para entrenamiento: {missing_required}"
            )

        if "medication" not in data.columns:
            data["medication"] = ""

        rows = data.to_dict(orient="records")
        engineered = pd.DataFrame([cls._build_feature_dict(r) for r in rows])

        numeric_cols = engineered.select_dtypes(include=[np.number]).columns.tolist()
        engineered[numeric_cols] = engineered[numeric_cols].fillna(
            engineered[numeric_cols].median()
        )

        return engineered


def detect_target_column(df: pd.DataFrame) -> str:
    lower = {c.lower(): c for c in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lower:
            return lower[candidate]

    # Fallback para nombres que contienen 'hypertension'
    for c in df.columns:
        if "hypertension" in c.lower():
            return c

    raise ValueError(
        "No se encontró columna target. Usa una de: hypertension, has_hypertension, target, risk, label, diagnosis"
    )


def save_model_bundle(
    model: Any,
    feature_columns: list[str],
    training_stats: dict,
    model_path: str,
    meta_path: str,
    mlflow_info: dict[str, Any] | None = None,
) -> None:
    model_path_obj = Path(model_path)
    meta_path_obj = Path(meta_path)
    model_path_obj.parent.mkdir(parents=True, exist_ok=True)
    meta_path_obj.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path_obj)
    with meta_path_obj.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_columns": feature_columns,
                "training_stats": training_stats,
                "mlflow": mlflow_info or {},
            },
            f,
            indent=2,
        )


def load_model_bundle(model_path: str, meta_path: str) -> LoadedModel:
    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return LoadedModel(
        model=model,
        feature_columns=meta["feature_columns"],
        training_stats=meta.get("training_stats", {}),
        mlflow=meta.get("mlflow", {}),
    )
