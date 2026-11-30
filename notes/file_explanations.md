# Detailed File Explanations - MLOps Pipeline

This document provides comprehensive, detailed explanations for every Python file in the Emotion-Detection project. Each explanation covers what the file does, key functions, how they connect, and why each step matters for the pipeline.

---

## 1. `emotion_detection/dataset.py` (Stage: data_ingestion)

### Purpose
This is **Stage 1** of the DVC pipeline. It downloads raw tweet data from the internet, filters it to only happiness and sadness emotions, and splits it into train/test sets. These outputs become the input for Stage 2 (data_preprocessing).

### Key Functions Explained

#### `load_params(params_path="params.yaml")` 📖
**What it does:** Reads `params.yaml` and extracts the `test_size` parameter.

```python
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
```

**Parameters:**
- `params_path`: Path to params.yaml file (default: "params.yaml" in project root)

**Returns:** A float value for test_size (currently 0.4 = 40% test data)

**Why it matters:**
- Controls what percentage of data goes to testing vs training
- Fixed at 0.4 means 60% training, 40% testing
- Extracted from params.yaml so you can change it without editing code
- Ensures reproducible train/test splits across runs

**Example:** With `test_size: 0.4` in params.yaml, if you have 1000 tweets after filtering, 600 go to training and 400 to testing.

---

#### `download_data(url=DATA_URL)` 🌐
**What it does:** Downloads the tweet emotions dataset from a GitHub URL and validates it has the required columns.

```python
DATA_URL: str = (
    "https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/"
    "main/tweet_emotions.csv"
)

def download_data(url: str = DATA_URL) -> pd.DataFrame:
    """Download dataset from URL and validate required columns."""
    try:
        df = pd.read_csv(url)
    except Exception as exc:
        raise Exception(f"Failed to download dataset from {url}: {exc}") from exc

    REQUIRED_COLUMNS: set[str] = {"tweet_id", "sentiment"}
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise Exception(f"Dataset missing required columns: {missing}")

    return df
```

**Key details:**
- `DATA_URL`: Fixed URL pointing to `tweet_emotions.csv` on GitHub
- `REQUIRED_COLUMNS`: Ensures the dataset has `tweet_id` and `sentiment` columns
- Validates data structure immediately after downloading
- Raises clear error message if columns are missing

**Why it matters:**
- Ensures data integrity before processing
- Prevents confusing errors later in the pipeline
- The URL is pinned to a specific repo/commit for reproducibility

---

#### `preprocess(df=pd.DataFrame)` 🧹
**What it does:** Drops unnecessary columns, filters to happiness/sadness only, and label-encodes the emotions.

```python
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
```

**Step-by-step:**
1. `df.drop(columns=["tweet_id"])`: Removes the tweet_id column (not needed for modeling)
2. `df["sentiment"].isin(["happiness", "sadness"])`: Keeps only rows with these two emotions
3. `.copy()`: Makes a copy to avoid SettingWithCopyWarning
4. `.replace({"happiness": 1, "sadness": 0})`: Converts text labels to numbers (1=happy, 0=sad)

**Why it matters:**
- Reduces 6 emotions to 2 (happy/sad) for binary classification
- Label encoding converts text → numbers models can use
- Removes irrelevant columns to reduce noise

---

#### `main()` 🏭
**What it does:** Orchestrates the entire data ingestion process.

```python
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
```

**The complete flow:**
1. Load `test_size` from params.yaml
2. Download full dataset from GitHub
3. Preprocess: filter to happy/sad, label-encode, drop tweet_id
4. Split data: `train_test_split(test_size=test_size, random_state=42)`
   - `random_state=42` ensures same split every time (reproducibility)
5. Create `data/raw/` directory if it doesn't exist
6. Save train.csv and test.csv to `data/raw/`

**Output files:**
- `data/raw/train.csv` - Training data (60% of filtered data)
- `data/raw/test.csv` - Testing data (40% of filtered data)

**Why it matters:**
- First stage sets up the entire pipeline
- The `random_state=42` ensures reproducible splits
- Output format (CSV) is consistent with later stages
- DVC tracks these files and knows when to re-run

---

## 2. `emotion_detection/data_preprocessing.py` (Stage: data_preprocessing)

### Purpose
This is **Stage 2** of the DVC pipeline. It takes the raw CSV files from Stage 1, cleans the text content (lowercasing, NaN handling), and saves cleaned versions. This output becomes the input for Stage 3 (feature_engg).

### Key Functions Explained

#### `load_params(params_path="params.yaml")` 📖
**What it does:** Reads `params.yaml` and extracts `test_size`.

```python
def load_params(params_path: str = "params.yaml") -> float:
    """Load test_size from params.yaml."""
    try:
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise Exception(f"params.yaml not found at {params_path}") from exc
    except yaml.YAMLError as exc:
        raise Exception(f"Invalid YAML in params.yaml: {exc}") from exc

    try:
        return params["data_ingestion"]["test_size"]
    except (TypeError, KeyError) as exc:
        raise Exception("Missing 'data_ingestion.test_size' key in params.yaml") from exc
```

**Same as dataset.py** - loads the test_size parameter from params.yaml.

**Why it matters:**
- Even though this stage doesn't use test_size for splitting, it still reads it
- Ensures consistency across all stages
- Reads the same params.yaml file

---

#### `clean_text(df=pd.DataFrame)` 🧼
**What it does:** Lowercases all text content and fills NaN values with empty strings.

```python
def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase content, fill NaN with empty string."""
    df = df.copy()
    if "content" in df.columns:
        df["content"] = df["content"].fillna("").astype(str).str.lower()
    return df
```

**Step-by-step:**
1. `df = df.copy()`: Makes a copy to avoid modifying original data
2. `if "content" in df.columns:`: Checks column exists before processing
3. `df["content"].fillna("")`: Replaces NaN/None values with empty string ""
4. `.astype(str)`: Ensures all values are strings
5. `.str.lower()`: Converts all text to lowercase

**Example:**
```
Before: "I LOVE This MOVIE!"  →  After: "i love this movie!"
Before: NaN                     →  After: ""
Before: "He's happy!"         →  After: "he's happy!"
```

**Why it matters:**
- Text normalization ensures consistency
- Lowercasing means "Happy", "happy", "HAPPY" all become the same
- Filling NaN prevents errors when processing text
- Makes the feature extraction step work correctly

---

#### `main()` 🏭
**What it does:** Orchestrates the data preprocessing process.

```python
def main():
    test_size = load_params()
    logger.info("Loaded test_size=%s from params.yaml", test_size)

    raw_dir = Path(DATA_PATH_RAW)      # "data/raw"
    processed_dir = Path(DATA_PATH_PROCESSED)  # "data/processed"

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
```

**The complete flow:**
1. Load test_size from params.yaml (for consistency, though not used in this stage)
2. Define paths: `data/raw/` for input, `data/processed/` for output
3. Load raw train.csv and test.csv from Stage 1
4. Log how many rows loaded
5. Apply `clean_text()` to both train and test data
6. Create `data/processed/` directory if needed
7. Save cleaned train.csv and test.csv

**Output files:**
- `data/processed/train.csv` - Cleaned training data
- `data/processed/test.csv` - Cleaned testing data

**Why it matters:**
- Second stage prepares data for feature extraction
- Clean text is essential for consistent word counting
- Output format matches what feature_engg.py expects
- DVC tracks these files and knows when to re-run

---

## 3. `emotion_detection/features.py` (Stage: feature_engg)

### Purpose
This is **Stage 3** of the DVC pipeline. It transforms cleaned text data into numerical features using Bag of Words (CountVectorizer). This is the critical bridge between raw text and machine learning models.

### Key Functions Explained

#### `load_params(params_path="params.yaml")` 📖
**What it does:** Reads `params.yaml` and extracts `max_features`.

```python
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
```

**Key parameter:**
- `max_features: 500`: Only use the top 500 most common words

**Why it matters:**
- Controls dimensionality of the feature space
- Smaller = faster training, might lose important words
- Larger = slower training, captures more detail
- Set to 500 in params.yaml for balance

---

#### `load_processed_data(output_dir="data/processed")` 📊
**What it does:** Loads cleaned CSV data and filters to only happiness/sadness, then label-encodes.

```python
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
```

**What's happening:**
1. Read `data/processed/train.csv` and `test.csv` (output from Stage 2)
2. Keep only rows where sentiment is "happiness" or "sadness"
3. Convert "happiness" → 1, "sadness" → 0

**Why it matters:**
- Ensures consistency with Stage 1's filtering
- Binary classification requires only 2 classes
- Label encoding makes labels usable by sklearn

---

#### `apply_bag_of_words(train, test, vectorizer)` 🧮
**What it does:** The core feature engineering - turns text into word count numbers.

```python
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
```

**What is "Bag of Words"?**

**The concept:**
- You have tweets: `["i am happy", "she is sad", "they are happy"]`
- CountVectorizer says: "I'll remember the top 500 most common words"
- Each tweet becomes a row of numbers showing how many times each word appears

**Example with max_features=5 (for simplicity):**
```
Words remembered: ["i", "am", "happy", "sad", "today"]

Tweet: "i am happy today"
Result: [1, 1, 1, 0, 1]  # i=1, am=1, happy=1, sad=0, today=1

Tweet: "she is sad"
Result: [0, 0, 0, 1, 0]  # Only sad appears once
```

**Key parameters:**
- `max_features=500`: Only remember top 500 words
- `fit_transform(X_train)`: Fits vectorizer on training data, then transforms
- `transform(X_test)`: Uses the SAME words/vocabulary from training

**Critically important:**
- `fit_transform()` on TRAINING data only: Learns which words are important
- `transform()` on TEST data: Uses the SAME vocabulary, no peeking!
- This prevents data leakage (using test information during training)

**Why it matters:**
- This is the most important transformation in the pipeline
- Turns unstructured text → structured numbers
- Controls feature space dimensionality
- Must be fit only on training data to avoid cheating

---

#### `save_features(train_df, test_df, output_dir="data/features")` 💾
**What it does:** Saves the numerical features to CSV files.

```python
def save_features(train_df, test_df, output_dir: str = DATA_PATH_FEATURES):
    import os
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train_bow.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_bow.csv"), index=False)
```

**Step-by-step:**
1. `os.makedirs(output_dir, exist_ok=True)`: Creates `data/features/` directory if needed
2. `train_df.to_csv(...)`: Saves training features to CSV
3. `test_df.to_csv(...)`: Saves testing features to CSV

**Output files:**
- `data/features/train_bow.csv` - Training features (word counts + labels)
- `data/features/test_bow.csv` - Testing features (word counts + labels)

**Why it matters:**
- These CSV files become inputs to model_building (train.py)
- DVC tracks these files and knows when to re-run this stage
- The `_bow` suffix means "Bag of Words"
- Consistent format expected by train.py

---

#### `main()` 🏭
**What it does:** Orchestrates the entire feature engineering process.

```python
def main():
    max_features = load_params()
    logger.info("Loaded max_features=%s from params.yaml", max_features)

    train_data, test_data = load_processed_data()
    logger.info("Loaded processed data with %d rows each", len(train_data), len(test_data))

    vectorizer = CountVectorizer(max_features=max_features)
    train_df, test_df = apply_bag_of_words(train_data, test_data, vectorizer)
    save_features(train_df, test_df)

    logger.info("Feature engineering completed successfully")
```

**The complete flow:**
1. Load `max_features` from params.yaml (500)
2. Load cleaned data from `data/processed/` (output from Stage 2)
3. Create `CountVectorizer(max_features=500)`
4. Transform text → word count numbers
5. Save to `data/features/train_bow.csv` and `test_bow.csv`

**Output files:**
- `data/features/train_bow.csv` - Training features
- `data/features/test_bow.csv` - Testing features

**Why it matters:**
- Third stage creates the actual features the model will use
- `max_features=500` controls model complexity
- Output format is consistent with what train.py expects
- DVC tracks these files for reproducibility

---

## 4. `emotion_detection/modeling/train.py` (Stage: model_building)

### Purpose
This is **Stage 4** of the DVC pipeline. It trains a Gradient Boosting Classifier model on the features from Stage 3, then saves the trained model to disk.

### Key Functions Explained

#### `load_params(params_path="params.yaml")` 📖
**What it does:** Reads `params.yaml` and extracts model hyperparameters.

```python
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
```

**What it returns:** A dictionary with model hyperparameters:

```python
{
    "n_estimators": 80,      # Number of decision trees
    "learning_rate": 0.2     # How fast to learn
}
```

**Why it matters:**
- All hyperparameters are in one place (params.yaml)
- Easy to experiment: just change numbers in params.yaml
- No need to modify code to try different settings
- Ensures reproducible training

**params.yaml model_building section:**
```yaml
model_building:
  n_estimators: 80
  learning_rate: 0.2
```

---

#### `load_processed_data(output_dir="data/features")` 📊
**What it does:** Loads the Bag of Words features from Stage 3.

```python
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
```

**What the CSV files contain:**
- `train_bow.csv` and `test_bow.csv` from Stage 3
- Columns: `feature_0`, `feature_1`, ..., `feature_499`, `label`
- `feature_0` through `feature_499`: Word count numbers
- `label`: 1 = happiness, 0 = sadness

**Why it matters:**
- This is the bridge between feature engineering and model training
- Reads the numerical features created in Stage 3
- Ensures data format is consistent

---

#### `train_model(model, X_train, y_train, X_test, y_test)` 🏋️
**What it does:** Trains the model and evaluates performance.

```python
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
```

**Step-by-step:**
1. `model.fit(X_train, y_train)`: Trains the GradientBoostingClassifier
   - X_train: Word count features for training data
   - y_train: Labels (1=happy, 0=sad) for training data
2. `model.score(X_train, y_train)`: Calculates training accuracy
   - Percentage of training examples classified correctly
3. `model.score(X_test, y_test)`: Calculates test accuracy
   - Percentage of testing examples classified correctly

**Why it matters:**
- Actually trains the machine learning model
- Reports both training and test accuracy
- Helps detect overfitting (if train >> test)
- Uses logger to record progress

**Model being trained:**
- `GradientBoostingClassifier` from sklearn.ensemble
- An ensemble method that builds many small decision trees
- Each tree tries to fix what the previous trees got wrong

---

#### `save_model(model, output_dir="models")` 💾
**What it does:** Saves the trained model to disk using joblib.

```python
def save_model(model, output_dir: str = DATA_PATH_MODEL):
    os.makedirs(output_dir, exist_ok=True)
    model_path = Path(output_dir) / "model.pkl"
    try:
        joblib.dump(model, model_path)
        logger.info("Model saved to %s", model_path)
    except Exception as exc:
        raise Exception(f"Failed to save model: {exc}")
```

**Step-by-step:**
1. `os.makedirs(output_dir, exist_ok=True)`: Creates `models/` directory if needed
2. `model_path = Path(output_dir) / "model.pkl"`: Path is `models/model.pkl`
3. `joblib.dump(model, model_path)`: Serializes the model to disk

**Why it matters:**
- Saves the trained model for later use
- `joblib` is efficient for large numpy arrays (which models contain)
- DVC tracks this file and knows when to re-run this stage
- Without this, you'd have to retrain every time you want to use the model

**Output files:**
- `models/model.pkl` - Trained GradientBoosting model

---

#### `main()` 🏭
**What it does:** Orchestrates the entire model training process.

```python
def main():
    params = load_params()
    logger.info("Loaded params: n_estimators=%s, learning_rate=%s",
                 params.get("n_estimators"), params.get("learning_rate"))

    train_data, test_data = load_processed_data(DATA_PATH_FEATURES)
    X_train = train_data.iloc[:, :-1].values   # All columns except last → features
    y_train = train_data.iloc[:, -1].values    # Last column → labels
    X_test = test_data.iloc[:, :-1].values
    y_test = test_data.iloc[:, -1].values

    logger.info("Training data shape: X=%s, y=%s", X_train.shape, y_train.shape)
    logger.info("y_train unique: %s", np.unique(y_train))

    model = GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100),
                                        learning_rate=params.get("learning_rate", 0.1))
    train_model(model, X_train, y_train, X_test, y_test)

    save_model(model, DATA_PATH_MODEL)
    logger.info("Model built successfully")
```

**The complete flow:**
1. Load hyperparameters from params.yaml (n_estimators=80, learning_rate=0.2)
2. Load features from `data/features/` (output from Stage 3)
3. Split features/labels:
   - `iloc[:, :-1]`: All columns except the last one (the `label` column)
   - `iloc[:, -1]`: Just the last column (the `label` column)
4. Log data shapes and unique labels
5. Create `GradientBoostingClassifier` with:
   - `n_estimators=80`: Build 80 decision trees
   - `learning_rate=0.2`: Learn at rate 0.2
6. Train the model
7. Save the trained model to `models/model.pkl`

**Why it matters:**
- Fourth stage actually trains the machine learning model
- Hyperparameters control model complexity and learning speed
- Data shape logging helps debug dimension mismatches
- Model is saved for evaluation in Stage 5

---

## 5. `emotion_detection/modeling/predict.py` (Stage: model_eval)

### Purpose
This is **Stage 5** of the DVC pipeline. It evaluates the trained model's performance on test data and saves metrics to a JSON file.

### Key Functions Explained

#### `load_model(model_path="models/model.pkl")` 📥
**What it does:** Loads the trained model from disk.

```python
def load_model(model_path: str = "models/model.pkl"):
    try:
        return joblib.load(model_path)
    except Exception as exc:
        raise Exception(f"Failed to load model from {model_path}: {exc}")
```

**Step-by-step:**
1. `joblib.load(model_path)`: Deserializes the model from `models/model.pkl`
2. Returns the trained GradientBoostingClassifier model
3. Wraps in try/except for clear error messages

**Why it matters:**
- Loads the model that was saved in Stage 4
- Required before you can make predictions
- DVC tracks this file and knows when to re-run this stage

**Output:**
- Trained model object (GradientBoostingClassifier)

---

#### `evaluate(model, X_test, y_test)` 📊
**What it does:** Calculates evaluation metrics (accuracy, precision, recall, AUC).

```python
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
```

**Step-by-step:**
1. `model.predict(X_test)`: Make predictions on test data
   - Returns predicted labels (0 or 1 for binary)
2. `model.predict_proba(X_test)`: Get prediction probabilities
   - Returns probabilities for each class
3. Handle binary vs multiclass:
   - If 2 classes (binary): `y_pred_proba[:, 1]` = probability of class 1 (happiness)
   - If more classes: use all probabilities
4. Calculate metrics:
   - `accuracy_score`: Overall percentage correct
   - `precision_score`: When model says "1", how often is it correct? Uses `average=None[1]` for binary
   - `recall_score`: Of all actual "1"s, how many did we catch? Uses `average=None[1]` for binary
   - `roc_auc_score`: Model's ability to distinguish classes

**Critical sklearn 1.9.0 changes:**
- `precision_score(..., average=None)[1]`: Instead of `average='binary'`
- `roc_auc_score(..., multi_class="ovr")`: Must specify multi_class method

**Why it matters:**
- This is where you measure if the model actually works
- Four metrics give different perspectives on performance
- Precision tells you: "When I predict happy, am I right?"
- Recall tells you: "Of all actual happy tweets, did I catch them all?"
- AUC tells you: "Overall, how good is the model at distinguishing?"

**Output:** Dictionary with 4 metrics:
```python
{
    "accuracy": 0.75,    # % correct overall
    "precision": 0.70,   # When model says "happy", 70% we're right
    "recall": 0.83,      # We catch 83% of actual happy tweets
    "auc": 0.84          # 84% chance model ranks a random happy higher than sad
}
```

---

#### `save_metrics(metrics, output_file="metrics.json")` 💾
**What it does:** Saves the evaluation metrics to a JSON file.

```python
def save_metrics(metrics, output_file: str = "metrics.json"):
    with open(output_file, "w") as file:
        json.dump(metrics, file, indent=4)
```

**Step-by-step:**
1. Open `metrics.json` in write mode
2. `json.dump(metrics, file, indent=4)`: Write the dictionary as formatted JSON

**Output file:**
- `metrics.json` - Contains 4 metrics with pretty formatting

**Example content:**
```json
{
    "accuracy": 0.739,
    "precision": 0.6954,
    "recall": 0.8342,
    "auc": 0.8241
}
```

**Why it matters:**
- Fifth and final stage produces the results
- JSON format is easy to read and compare
- DVC tracks this file and knows when to re-run this stage
- Allows comparison with reference values (the ml-pipeline-demo metrics)

---

#### `main()` 🏭
**What it does:** Orchestrates the entire model evaluation process.

```python
def main():
    # Load params from params.yaml (already available in project root)
    import yaml
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    logger.info("Loaded params: max_features=%s",
                 params.get("feature_engg", {}).get("max_features", "N/A"))

    train_data = pd.read_csv("data/features/train_bow.csv")
    test_data = pd.read_csv("data/features/test_bow.csv")
    X_test = test_data.iloc[:, :-1].values   # Feature columns
    y_test = test_data.iloc[:, -1].values    # Label column

    model = load_model()          # Load trained model from Stage 4
    metrics = evaluate(model, X_test, y_test)  # Calculate metrics
    save_metrics(metrics, "metrics.json")  # Save to file
    logger.info("Metrics written to metrics.json")
    logger.info(
        "Accuracy: %.4f | Precision: %.4f | Recall: %.4f | AUC: %.4f",
        metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["auc"],
    )
```

**The complete flow:**
1. Load params.yaml (mainly for logging, to confirm max_features=500)
2. Load test features from `data/features/train_bow.csv`
3. Load test features from `data/features/test_bow.csv`
4. Extract X_test (all columns except last → word count features)
5. Extract y_test (last column → true labels: 0=sad, 1=happy)
6. Load trained model from `models/model.pkl` (output from Stage 4)
7. Evaluate model on test data → get 4 metrics
8. Save metrics to `metrics.json`
9. Log the metrics nicely

**Why it matters:**
- Final stage produces the results
- Compares model performance against the reference demo values
- All metrics are logged for reproducibility
- Determines if the pipeline is working correctly

---

## 6. `emotion_detection/__init__.py` 📦

### Purpose
This file makes `emotion_detection` a Python package (importable module). It's relatively simple compared to the other files.

### Current Content:
```python
from emotion_detection import config  # noqa: F401
```

**What it does:**
1. Imports the `config` module from the same package
2. `# noqa: F401` suppresses the "imported but unused" lint warning
3. Makes the package structure valid

**Why it matters:**
- Without this, you couldn't do `from emotion_detection import ...`
- Essential for the package to work as a Python module
- The earlier issue `ImportError: cannot import name 'REPSORTS_DIR' from emotion_detection.config` was fixed here

**Current state:** Fixed to just import config without trying to export specific names that didn't exist.

---

## 7. `emotion_detection/config.py` 🗺️

### Purpose
This file stores useful variables and configuration paths for the entire project. It's used by other modules to know where things are.

### Key Contents:

```python
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file if it exists
load_dotenv()

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# If tqdm is installed, configure loguru with tqdm.write
try:
    from tqdm import tqdm
    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass
```

**Path Configuration:**
- `PROJ_ROOT`: Project root directory (parent of emotion_detection/ folder)
- `DATA_DIR`: `emotion_detection/../data/` → the project's data/ folder
- `RAW_DATA_DIR`: `data/raw/` where raw CSV files are stored
- `INTERIM_DATA_DIR`: `data/interim/` (intermediate data, currently .gitkeep only)
- `PROCESSED_DATA_DIR`: `data/processed/` cleaned data from Stage 2
- `EXTERNAL_DATA_DIR`: `data/external/` (external data, currently .gitkeep only)
- `MODELS_DIR`: `models/` where trained model is stored
- `REPORTS_DIR`: `reports/` for generated reports
- `FIGURES_DIR`: `reports/figures/` for generated plots

**Environment loading:**
- `load_dotenv()`: Loads `.env` file if it exists for environment variables

**Tqdm/loguru configuration:**
- If `tqdm` is installed, configures loguru to write progress bars
- Makes log output cleaner in terminal

**Why it matters:**
- Centralized place for all file paths
- If you move folders, you only change this file
- Other modules import from here to get correct paths
- The `PROJ_ROOT` calculation (`Path(__file__).resolve().parents[1]`) ensures paths work regardless of where you run the code from

**Common imports from this module:**
Other files import specific paths:
- `from emotion_detection.config import FIGURES_DIR, PROCESSED_DATA_DIR` (in plots.py)
- Or they define their own paths based on this pattern

---

## 8. `emotion_detection/plots.py` 📈

### Purpose
This file is set up for generating plots/visualizations, but currently has a basic placeholder implementation using Typer.

### Current Content:
```python
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import typer

from emotion_detection.config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPROPRIATE ----
    input_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    output_path: Path = FIGURES_DIR / "plot.png",
    # -----------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Generating plot from data...")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Something happened for iteration 5.")
    logger.success("Plot generation complete.")
    # -----------------------------------------


if __name__ == "__main__":
    app()
```

**What it does:**
1. Sets up a Typer CLI application
2. Creates a `main` command that can be run from terminal
3. Has default paths for input and output
4. Currently just logs a message and iterates 10 times (placeholder)

**Key components:**
- `from emotion_detection.config import FIGURES_DIR, PROCESSED_DATA_DIR`: Imports path config
- `app = typer.Typer()`: Creates the CLI app
- `@app.command()`: Decorator that defines a command
- `main()` function: The actual command logic
- `input_path`: Default is `data/interim/dataset.csv`
- `output_path`: Default is `figures/plot.png`

**Why it matters:**
- Provides a structure for adding data visualizations later
- Uses Typer for clean CLI interface (like `python -m emotion_detection.plots`)
- Paths are configured through config.py so they work anywhere
- Currently a placeholder - you'd add actual plotting code (matplotlib, plotly, etc.)

**To make it do real plots, you'd:**
1. Add `import matplotlib.pyplot as plt` or `import plotly.express as px`
2. Replace the placeholder loop with actual plotting code
3. Save the figure to `output_path`
4. Run via `python -m emotion_detection.plots` or `typer run plots.py`

---

## Pipeline Summary - All Stages Together

```
┌─────────────────────────────────────────────────────────────────┐
│                   EMOtION DETECTION ML PIPELINE                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  STAGE 1: dataset.py (data_ingestion)                         │
│  │  Download tweets → Filter to happy/sad → Split train/test   │
│  │  Output: data/raw/train.csv, data/raw/test.csv              │
│  └─────────────────────────────────────────────────────────────┘
│                                                                 │
│  STAGE 2: data_preprocessing.py (data_preprocessing)          │
│  │  Clean text → Lowercase → Fix NaN                           │
│  │  Output: data/processed/train.csv, data/processed/test.csv  │
│  └─────────────────────────────────────────────────────────────┘
│                                                                 │
│  STAGE 3: features.py (feature_engg)                          │
│  │  Text → Bag of Words → Word counts                          │
│  │  Output: data/features/train_bow.csv, data/features/test_bow.csv│
│  └─────────────────────────────────────────────────────────────┘
│                                                                 │
│  STAGE 4: modeling/train.py (model_building)                    │
│  │  Features → GradientBoostingClassifier → Train model          │
│  │  Output: models/model.pkl                                     │
│  └─────────────────────────────────────────────────────────────┘
│                                                                 │
│  STAGE 5: modeling/predict.py (model_eval)                      │
│  │  Model + Test data → Metrics (accuracy, precision, recall, auc)│
│  │  Output: metrics.json                                         │
│  └─────────────────────────────────────────────────────────────┘
│                                                                 │
│  Result: metrics.json with performance numbers                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Common Issues & Fixes Summary

| File | Common Error | Fix |
|------|-------------|-----|
| `dataset.py` | `ModuleNotFoundError: loguru` | `pip install -r requirements.txt` |
| `dataset.py` | `Cannot save file into non-existent directory` | Added `os.makedirs(RAW_DATA_DIR, exist_ok=True)` |
| `data_preprocessing.py` | Raw data not found | Ensure Stage 1 ran first (`dvc repro`) |
| `features.py` | `max_features` dimension mismatch | Check `params.yaml` max_features=500 matches data |
| `train.py` | `average='binary'` error (sklearn 1.9.0) | Changed to `average=None[1]` in predict.py |
| `predict.py` | `roc_auc_score multi_class error` | Added `multi_class="ovr"` |
| `predict.py` | Model not found | Run `dvc repro` to train and save model |
| `__init__.py` | `ImportError: REPSORTS_DIR` | Fixed to just `from emotion_detection import config` |
| `.gitignore` | `__pycache__` and `.env` staged to git | Updated to exclude them |

---

## How Each File Connects to the Next

```
dataset.py output (data/raw/) ────→  data_preprocessing.py input
    ↓                                  ↓
data_preprocessing.py output (data/processed/)  →  features.py input
    ↓                                  ↓
features.py output (data/features/)  →  train.py input
    ↓                                  ↓
train.py output (models/model.pkl)  →  predict.py input
    ↓                                  ↓
predict.py output (metrics.json)  ←  DVC tracks entire chain
```

Each stage:
1. Reads outputs from the previous stage
2. Writes outputs for the next stage
3. Is tracked by DVC (via dvc.yaml, dvc.lock)
4. Only re-runs if its inputs/params change

This is why `dvc repro` is the command you run - it executes all 5 stages in order, or skips stages that haven't changed.