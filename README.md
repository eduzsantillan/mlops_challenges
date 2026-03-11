# Challenge 1 - Hypertension Risk Prediction API

FastAPI para inferencia de riesgo de hipertensión sobre el dataset de Kaggle:
`miadul/hypertension-risk-prediction-dataset`.

## Alcance

- Entrenamiento supervisado (RandomForestClassifier).
- Feature engineering sobre variables clínicas y de estilo de vida.
- Seguridad en inferencia (`x-api-key` + rate limit por minuto).
- Data quality checks en entrada (schema + reglas + OOD warning).
- Monitorización básica (latencia, estatus, volumen) en terminal y `/metrics`.

## Estructura

- `training/download_dataset.py`: descarga dataset.
- `training/train_model.py`: entrenamiento y persistencia de artefactos.
- `app/main.py`: API (`/health`, `/predict`, `/metrics`).
- `app/model_service.py`: normalización, features, target detection, IO de modelo.
- `app/security.py`: API key + limiter.
- `app/quality.py`: validación de calidad de datos.
- `app/monitoring.py`: métricas de ejecución.

## Ejecución

```bash
cd /Users/eduzuniga/Development/mioti/mlops/challenge_1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python3 training/download_dataset.py
PYTHONPATH=. python3 training/train_model.py
PYTHONPATH=. uvicorn app.main:app --reload --port 8000
```

## Inferencia

```bash
curl -s -X POST 'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: change-me' \
  -d '{
    "age": 52,
    "salt_intake": 10.3,
    "stress_score": 8,
    "bp_history": "Elevated",
    "sleep_duration": 5.4,
    "bmi": 31.2,
    "medication": "Amlodipine",
    "family_history": "Yes",
    "exercise_level": "Low",
    "smoking_status": "Smoker"
  }'
```

## Endpoints

- `GET /health`: estado de servicio y modelo cargado.
- `POST /predict`: inferencia con controles de seguridad/calidad.
- `GET /metrics`: snapshot de métricas operativas.

## Variables de entorno

```env
API_KEY=change-me
RATE_LIMIT_PER_MINUTE=60
MODEL_PATH=models/hypertension_model.joblib
MODEL_META_PATH=models/metadata.json
LOG_LEVEL=INFO
```

## Features

Base (normalizadas): `age`, `salt_intake`, `stress_score`, `bp_history_score`, `sleep_duration`, `bmi`, `family_history_flag`, `exercise_score`, `smoking_score`, `medication_score`.

Derivadas: `salt_stress_index`, `bmi_age_interaction`, `sleep_debt`, `stress_sleep_ratio`, `history_family_combo`, `unhealthy_lifestyle_score`.

## Notas

- El target se detecta de forma robusta (`Has_Hypertension` y variantes con `hypertension`).
- Se generan dos artefactos: `models/hypertension_model.joblib` y `models/metadata.json`.
