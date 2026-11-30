import os
from pathlib import Path
from loguru import logger
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

DATA_URL: str = (
    "https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/"
    "main/tweet_emotions.csv"
)
REQUIRED_COLUMNS: set[str] = {"tweet_id", "sentiment"}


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


def download_data(url: str = DATA_URL) -> pd.DataFrame:
    """Download dataset from URL and validate required columns."""
    try:
        df = pd.read_csv(url)
    except Exception as exc:
        raise Exception(f"Failed to download dataset from {url}: {exc}") from exc

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise Exception(f"Dataset missing required columns: {missing}")

    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Drop tweet_id, filter to happiness/sadness, and label-encode."""
    try:
        df = df.drop(columns=["tweet_id"])
        final_df = df[df["sentiment"].isin(["happiness", "sadness"])].copy()
        final_df["sentiment"] = final_df["sentiment"].replace(
            {"happiness": 1, "sadness": 0}
        )
    except KeyError as exc:
        raise Exception(f"Missing column during preprocessing: {exc}") from exc

    return final_df


def main():
    test_size = load_params()
    logger.info("Loaded test_size=%s from params.yaml", test_size)

    df = download_data()
    logger.info("Downloaded dataset with %d rows", len(df))

    final_df = preprocess(df)
    logger.info("Preprocessed dataset with %d rows", len(final_df))

    train_data, test_data = train_test_split(
        final_df, test_size=test_size, random_state=42
    )

    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    train_data.to_csv(RAW_DATA_DIR / "train.csv", index=False)
    test_data.to_csv(RAW_DATA_DIR / "test.csv", index=False)

    logger.info("Train rows: %d | Test rows: %d", len(train_data), len(test_data))
    logger.info("Data ingestion completed successfully")


if __name__ == "__main__":
    main()
