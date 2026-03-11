import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from app.model_service import (
    FeatureBuilder,
    detect_target_column,
    save_model_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/raw/hypertension_risk.csv",
        help="Ruta del CSV de entrenamiento",
    )
    parser.add_argument(
        "--model-path",
        default="models/hypertension_model.joblib",
        help="Ruta de salida del modelo",
    )
    parser.add_argument(
        "--meta-path",
        default="models/metadata.json",
        help="Ruta de salida de metadatos",
    )
    return parser.parse_args()


def build_training_stats(df: pd.DataFrame, features: list[str]) -> dict:
    stats = {}
    for col in features:
        if pd.api.types.is_numeric_dtype(df[col]):
            stats[col] = {
                "mean": float(np.mean(df[col])),
                "std": float(np.std(df[col])),
            }
    return stats


def main() -> None:
    args = parse_args()
    csv_path = Path(args.input)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"No existe el dataset en {csv_path}. Ejecuta training/download_dataset.py primero."
        )

    df_raw = pd.read_csv(csv_path)
    target_col = detect_target_column(df_raw)

    target = df_raw[target_col]
    if target.dtype == object:
        target = target.astype(str).str.lower().map(
            {
                "yes": 1,
                "true": 1,
                "high": 1,
                "1": 1,
                "no": 0,
                "false": 0,
                "low": 0,
                "0": 0,
            }
        )

    target = target.fillna(0).astype(int)

    df_features = FeatureBuilder.from_training_df(df_raw.drop(columns=[target_col]))
    feature_cols = df_features.columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        df_features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target if target.nunique() > 1 else None,
    )

    model = RandomForestClassifier(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    probas = model.predict_proba(x_test)[:, 1]

    print("Classification report:\n", classification_report(y_test, preds))
    print("ROC AUC:", round(roc_auc_score(y_test, probas), 4))

    stats = build_training_stats(df_features, feature_cols)
    save_model_bundle(model, feature_cols, stats, args.model_path, args.meta_path)
    print(f"Modelo guardado en {args.model_path}")
    print(f"Metadatos guardados en {args.meta_path}")


if __name__ == "__main__":
    main()
