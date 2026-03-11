from app.quality import DataQualityValidator


def test_quality_validator_accepts_valid_payload():
    validator = DataQualityValidator()
    result = validator.validate(
        {
            "age": 45,
            "salt_intake": 8.2,
            "stress_score": 5,
            "bp_history": "Normal",
            "sleep_duration": 7.2,
            "bmi": 27.1,
            "family_history": "Yes",
            "exercise_level": "Medium",
            "smoking_status": "Non-Smoker",
        }
    )
    assert result.is_valid is True
    assert result.errors == []


def test_quality_validator_rejects_missing_required():
    validator = DataQualityValidator()
    result = validator.validate({"age": 50})
    assert result.is_valid is False
    assert any("Campo requerido ausente" in err for err in result.errors)
