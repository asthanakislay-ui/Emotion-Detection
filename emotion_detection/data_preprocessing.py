import os
from pathlib import Path
from loguru import logger
import pandas as pd
import yaml

DATA_PATH_RAW: str = "data/raw"
DATA_PATH_PROCESSED: str = "data/processed"


def load_params(params_path: str = "params.yaml") -> float:
    """Load test_size from params.yaml."""
    try:
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise Exception(f"params.yaml not found at {params_path}") from exc
    except yaml.YAMLError as exc:
        raise Exception(f"Invalid YAML in {params_path}: {exc}") from exc

    try:
        return params["data_ingestion"]["test_size"]
    except (TypeError, KeyError) as exc:
        raise Exception("Missing 'data_ingestion.test_size' key in params.yaml") from exc


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase content, fill NaN with empty string."""
    df = df.copy()
    if "content" in df.columns:
        df["content"] = df["content"].fillna("").astype(str).str.lower()
    return df


def main():
    test_size = load_params()
    logger.info("Loaded test_size=%s from params.yaml", test_size)

    raw_dir = Path(DATA_PATH_RAW)
    processed_dir = Path(DATA_PATH_PROCESSED)

    try:
        train_data = pd.read_csv(raw_dir / "train.csv")
        test_data = pd.read_csv(raw_dir / "test.csv")
    except FileNotFoundError as exc:
        raise Exception(f"Raw data not found in {raw_dir}: {exc}") from exc

    logger.info("Loaded raw data: train=%d rows, test=%d rows", len(train_data), len(test_data))

    train_clean = clean_text(train_data)
    test_clean = clean_text(test_data)

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_clean.to_csv(processed_dir / "train.csv", index=False)
    test_clean.to_csv(processed_dir / "test.csv", index=False)

    logger.info("Data preprocessing completed successfully")


if __name__ == "__main__":
    main()
