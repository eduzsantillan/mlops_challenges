from fastapi.testclient import TestClient

from app.main import app
import app.main as main_mod


class DummyModel:
    def predict_proba(self, features):
        _ = features
        return [[0.2, 0.8]]


def valid_payload():
    return {
        "age": 52,
        "salt_intake": 10.3,
        "stress_score": 8,
        "bp_history": "Elevated",
        "sleep_duration": 5.4,
        "bmi": 31.2,
        "medication": "Amlodipine",
        "family_history": "Yes",
        "exercise_level": "Low",
        "smoking_status": "Smoker",
    }


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_predict_endpoint_authorized():
    main_mod.MODEL_BUNDLE = type(
        "Bundle",
        (),
        {
            "model": DummyModel(),
            "feature_columns": [
                "age",
                "salt_intake",
                "stress_score",
                "sleep_duration",
                "bmi",
                "bp_history_score",
                "family_history_flag",
                "exercise_score",
                "smoking_score",
                "medication_score",
                "salt_stress_index",
                "bmi_age_interaction",
                "sleep_debt",
                "stress_sleep_ratio",
                "history_family_combo",
                "unhealthy_lifestyle_score",
            ],
        },
    )()

    client = TestClient(app)
    response = client.post(
        "/predict", json=valid_payload(), headers={"x-api-key": "secret"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["risk_label"] == "high"


def test_predict_endpoint_unauthorized():
    client = TestClient(app)
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 401
