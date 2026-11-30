import logging
from pathlib import Path
from loguru import logger
import numpy as np
import pandas as pd
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import GradientBoostingClassifier
import yaml

logger = logging.getLogger(__name__)

DATA_PATH_MODEL: str = "models"
DATA_PATH_FEATURES: str = "data/features"


def load_params(params_path: str = "params.yaml"):
    try:
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise Exception(f"params.yaml not found at {params_path}") from exc
    except yaml.YAMLError as exc:
        raise Exception(f"Invalid YAML in params.yaml: {exc}") from exc

    if "model_building" not in params:
        raise Exception("Missing 'model_building' section in params.yaml")
    return params["model_building"]


def load_processed_data(output_dir: str = DATA_PATH_FEATURES):
    train_path = Path(output_dir) / "train_bow.csv"
    test_path = Path(output_dir) / "test_bow.csv"
    try:
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
    except FileNotFoundError as exc:
        raise Exception(f"Input CSV not found at {train_path}: {exc}") from exc
    except Exception as exc:
        raise Exception(f"Failed to read processed CSV files: {exc}") from exc
    return train_data, test_data


def train_model(model, X_train, y_train, X_test, y_test):
    try:
        logger.info("Training model...")
        model.fit(X_train, y_train)
    except Exception as exc:
        raise Exception(f"Model training failed: {exc}") from exc

    train_score = model.score(X_train, y_train)
    logger.info("Training accuracy: %.4f", train_score)

    test_score = model.score(X_test, y_test)
    logger.info("Test accuracy: %.4f", test_score)


def save_model(model, output_dir: str = DATA_PATH_MODEL):
    os.makedirs(output_dir, exist_ok=True)
    model_path = Path(output_dir) / "model.pkl"
    try:
        joblib.dump(model, model_path)
        logger.info("Model saved to %s", model_path)
    except Exception as exc:
        raise Exception(f"Failed to save model: {exc}")


import os
if __name__ == "__main__":
    params = load_params()
    logger.info("Loaded params: n_estimators=%s, learning_rate=%s",
                 params.get("n_estimators"), params.get("learning_rate"))

    train_data, test_data = load_processed_data(DATA_PATH_FEATURES)
    X_train = train_data.iloc[:, :-1].values
    y_train = train_data.iloc[:, -1].values
    X_test = test_data.iloc[:, :-1].values
    y_test = test_data.iloc[:, -1].values

    logger.info("Training data shape: X=%s, y=%s", X_train.shape, y_train.shape)
    logger.info("y_train unique: %s", np.unique(y_train))

    model = GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100),
                                        learning_rate=params.get("learning_rate", 0.1))
    train_model(model, X_train, y_train, X_test, y_test)

    save_model(model, DATA_PATH_MODEL)
    logger.info("Model built successfully")
