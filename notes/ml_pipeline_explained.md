# MLOps Pipeline Explained - For Dumb AF People Like Me

## Table of Contents
1. What is this project?
2. What is DVC and why are we using it?
3. What is the pipeline and what does it do?
4. File-by-file breakdown
5. How to run the whole thing
6. Common mistakes and how to fix them
7. What is each file actually doing? (code translation guide)
8. How to Build the Pipeline (For Future Reference)

---

## 8. How to Build the Pipeline (For Future Reference)

This guide explains each step of the pipeline and why it matters for future reproducibility.

### 8.1 Data Ingestion Stage
**Purpose**: Download raw data and prepare it for processing
**Why it matters**:
- Establishes the source of truth for your data
- Ensures the same raw data is used across all runs
- The GitHub URL is pinned to a specific commit, ensuring data consistency

**Key components**:
- `DATA_URL`: Fixed URL to the tweet_emotions.csv file
- `REQUIRED_COLUMNS`: Ensures the data has the right structure
- `test_size`: Controlled by `params.yaml` to maintain consistent train/test splits

### 8.2 Data Preprocessing Stage
**Purpose**: Clean and standardize the raw data
**Why it matters**:
- Makes text consistent (lowercasing, removing special characters)
- Handles missing values properly
- Filters to only relevant classes (happiness/sadness) for binary classification
- Ensures consistent data format for feature extraction

**Key components**:
- `clean_text()` function: Lowercases all content and fills NaN values
- Sentiment filtering: Only keeps "happiness" and "sadness" rows
- Label encoding: Converts text labels to numeric (1=happy, 0=sad)

### 8.3 Feature Engineering Stage
**Purpose**: Convert text data into numerical features for machine learning
**Why it matters**:
- Bag of Words (BoW) creates numerical representations of text
- Controls dimensionality with `max_features` parameter
- Maintains consistent feature representation across train/test splits
- Enables machine learning models to process text data

**Key components**:
- `CountVectorizer`: Converts text to word frequency counts
- `max_features=500`: Limits to top 500 most common words
- Saves train/test splits as CSV files for later use

### 8.4 Model Building Stage
**Purpose**: Train the machine learning model
**Why it matters**:
- Uses the processed features to learn patterns
- Hyperparameters are controlled via `params.yaml` for reproducibility
- Saves the trained model for later evaluation
- Gradient Boosting is used for its effectiveness with tabular data

**Key components**:
- `GradientBoostingClassifier`: Ensemble method that builds trees sequentially
- Hyperparameters controlled by `params.yaml` (n_estimators, learning_rate)
- Model saved as `models/model.pkl` using joblib for serialization

### 8.5 Model Evaluation Stage
**Purpose**: Evaluate model performance and save results
**Why it matters**:
- Calculates key metrics to measure success
- Ensures consistent evaluation across different runs
- Saves results in `metrics.json` for comparison with reference values
- Handles multiclass vs binary classification properly

**Key components**:
- `evaluate()` function: Calculates accuracy, precision, recall, AUC
- Proper handling of probability outputs for binary classification
- Uses `average=None` with `[1]` indexing for binary classification (sklearn 1.9.0 requirement)
- Saves results to `metrics.json` in a structured format

---

## How the Steps Connect

The pipeline flows like this:
```
Original Data (tweets) 
    ↓
Data Ingestion → Raw CSV files in data/raw/
    ↓
Data Preprocessing → Cleaned CSV files in data/processed/
    ↓
Feature Engineering → Numerical feature files in data/features/
    ↓
Model Building → Trained model in models/model.pkl
    ↓
Model Evaluation → Metrics in metrics.json
```

Each stage depends on the previous one:
- You can't preprocess data without raw data
- You can't engineer features without preprocessed data
- You can't build a model without features
- You can't evaluate without a trained model

---

## Significance for Future Reproducibility

This pipeline is designed for reproducibility because:

1. **Version Control**: 
   - All code is tracked in git
   - DVC tracks data and model files

2. **Configuration Management**:
   - All hyperparameters in `params.yaml`
   - Pipeline structure in `dvc.yaml`

3. **Deterministic Steps**:
   - Fixed random seed (42) for train/test split
   - Fixed GitHub URL for data source
   - Consistent feature extraction parameters

4. **Idempotent Execution**:
   - `dvc repro` only runs stages that need to be re-run
   - Skips unchanged stages to save time

5. **Self-Contained**:
   - All data paths are relative to project root
   - No hardcoded absolute paths (except DVC remote which is configured separately)

---

This "how to build" guide explains not just what each step does, but why it matters for ensuring the pipeline can be reproduced reliably in the future. This is critical for MLOps and helps prevent "it works on my machine" issues.