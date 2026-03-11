from pathlib import Path
import shutil

import kagglehub


DATASET_REF = "miadul/hypertension-risk-prediction-dataset"
DEST_DIR = Path("data/raw")
DEST_FILE = DEST_DIR / "hypertension_risk.csv"


def main() -> None:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    download_path = Path(kagglehub.dataset_download(DATASET_REF))

    csv_files = list(download_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No se encontró ningún CSV en el dataset descargado")

    source_csv = csv_files[0]
    shutil.copy2(source_csv, DEST_FILE)
    print(f"Dataset descargado en: {DEST_FILE}")


if __name__ == "__main__":
    main()
