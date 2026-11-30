from pathlib import Path
from loguru import logger
from tqdm import tqdm
import typer

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODELS_DIR: str = "models"
PROCESSED_DATA_DIR: str = "data/features"


def load_model(model_path: str = "model/model.pkl"):
    try:
        return joblib.load(model_path)
    except Exception as exc:
        raise Exception(f"Failed to load model from {model_path}: {exc}")


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": __import__('sklearn.metrics').accuracy_score(y_test, y_pred),
        "precision": __import__('sklearn.metrics').precision_score(y_test, y_pred),
        "recall": __import__('sklearn.metrics').recall_score(y_test, y_pred),
        "auc": __import__('sklearn.metrics').roc_auc_score(y_test, y_pred_proba),
    }


def save_metrics(metrics, output_file: str = "metrics.json"):
    with open(output_file, "w") as file:
        import json
        json.dump(metrics, file, indent=4)


if __name__ == "__main__":
    pass
