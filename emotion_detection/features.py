from pathlib import Path
from loguru import logger
from tqdm import tqdm
import typer
import pandas as pd
import numpy as np
import yaml
from sklearn.feature_extraction.text import CountVectorizer

logger = logging.getLogger(__name__)

DATA_PATH_PROCESSED: str = "data/processed"
DATA_PATH_FEATURES: str = "data/features"


def load_params():
    """Load max_features from params.yaml."""
    try:
        params = yaml.safe_load(open("params.yaml", "r"))
    except FileNotFoundError as exc:
        raise Exception("params.yaml not found") from exc
    except yaml.YAMLError as exc:
        raise Exception(f"Invalid YAML in params.yaml: {exc}") from exc

    if "feature_engg" not in params:
        raise Exception("Missing 'feature_engg' section in params.yaml")
    return params["feature_engg"]["max_features"]


def load_processed_data(output_dir: str = DATA_PATH_PROCESSED):
    train_path = Path(output_dir) / "train.csv"
    test_path = Path(output_dir) / "test.csv"
    try:
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
    except FileNotFoundError as exc:
        raise Exception(f"Input CSV not found at {train_path}: {exc}") from exc
    except Exception as exc:
        raise Exception(f"Failed to read processed CSV files: {exc}") from exc
    return train_data, test_data


def apply_bag_of_words(train, test, vectorizer):
    X_train = train["content"].fillna("").values
    y_train = train["sentiment"].values
    X_test = test["content"].fillna("").values
    y_test = test["sentiment"].values

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    train_df = pd.DataFrame(X_train_bow.toarray(), columns=[f"feature_{i}" for i in range(X_train_bow.shape[1])])
    train_df["label"] = y_train

    test_df = pd.DataFrame(X_test_bow.toarray(), columns=[f"feature_{i}" for i in range(X_test_bow.shape[1])])
    test_df["label"] = y_test

    return train_df, test_df


def save_features(train_df, test_df, output_dir: str = DATA_PATH_FEATURES):
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train_bow.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_bow.csv"), index=False)


if __name__ == "__main__":
    pass
