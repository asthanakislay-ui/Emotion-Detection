import json
import logging
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import typer

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score


logger = logging.getLogger(__name__)

MODELS_DIR: str = "models"
PROCESSED_DATA_DIR: str = "data/features"


def load_model(model_path: str = "models/model.pkl"):
    try:
        return joblib.load(model_path)
    except Exception as exc:
        raise Exception(f"Failed to load model from {model_path}: {exc}")


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    # Handle binary vs multiclass proba shape
    if y_pred_proba.shape[1] == 2:
        pos_proba = y_pred_proba[:, 1]
    else:
        pos_proba = y_pred_proba
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=None)[1],
        "recall": recall_score(y_test, y_pred, average=None)[1],
        "auc": roc_auc_score(y_test, pos_proba, multi_class="ovr"),
    }


def save_metrics(metrics, output_file: str = "metrics.json"):
    with open(output_file, "w") as file:
        json.dump(metrics, file, indent=4)


def main():
    # Load params from params.yaml (already available in project root)
    import yaml
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    logger.info("Loaded params: max_features=%s",
                 params.get("feature_engg", {}).get("max_features", "N/A"))

    train_data = pd.read_csv("data/features/train_bow.csv")
    test_data = pd.read_csv("data/features/test_bow.csv")
    X_test = test_data.iloc[:, :-1].values
    y_test = test_data.iloc[:, -1].values

    model = load_model()
    metrics = evaluate(model, X_test, y_test)
    save_metrics(metrics, "metrics.json")
    logger.info("Metrics written to metrics.json")
    logger.info(
        "Accuracy: %.4f | Precision: %.4f | Recall: %.4f | AUC: %.4f",
        metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["auc"],
    )


if __name__ == "__main__":
    main()
