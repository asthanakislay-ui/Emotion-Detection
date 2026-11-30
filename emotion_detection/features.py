from pathlib import Path
from loguru import logger
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer

DATA_PATH_PROCESSED: str = "data/processed"
DATA_PATH_FEATURES: str = "data/features"


def load_params(params_path: str = "params.yaml"):
    try:
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise Exception(f"params.yaml not found at {params_path}") from exc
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

    # Filter to only happiness and sadness (binary classification like the demo)
    try:
        filtered = train_data[train_data["sentiment"].isin(["happiness", "sadness"])].copy()
        filtered_test = test_data[test_data["sentiment"].isin(["happiness", "sadness"])].copy()
    except KeyError as exc:
        raise Exception(f"Column 'sentiment' missing during filtering: {exc}") from exc

    # Label-encode: happiness=1, sadness=0
    filtered["sentiment"] = filtered["sentiment"].replace({"happiness": 1, "sadness": 0})
    filtered_test["sentiment"] = filtered_test["sentiment"].replace({"happiness": 1, "sadness": 0})

    return filtered, filtered_test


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
    import os
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train_bow.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_bow.csv"), index=False)


def main():
    max_features = load_params()
    logger.info("Loaded max_features=%s from params.yaml", max_features)

    train_data, test_data = load_processed_data()
    logger.info("Loaded processed data with %d rows each", len(train_data), len(test_data))

    vectorizer = CountVectorizer(max_features=max_features)
    train_df, test_df = apply_bag_of_words(train_data, test_data, vectorizer)
    save_features(train_df, test_df)

    logger.info("Feature engineering completed successfully")


if __name__ == "__main__":
    main()
