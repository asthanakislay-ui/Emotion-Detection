# Dumb AF Cheatsheet

## THE ONE LINER YOU NEED

```bash
cd D:\MLOps\MLOps-projects\Emotion-Detection
pip install -r requirements.txt
dvc repro
cat metrics.json
```

That's it. Do those 3 things and you're good.

---

## What Each File Does (DON'T READ THE CODE, THIS IS DUMBER)

### `dvc.yaml`
- The recipe book
- Says what steps to do in what order
- DON'T TOUCH THIS UNLESS YOU BREAK THINGS

### `params.yaml`
- The knob file
- Change these numbers to experiment:
  - `test_size: 0.4` → 40% data held out for testing
  - `max_features: 500` → only remember top 500 words
  - `n_estimators: 80` → build 80 decision trees
  - `learning_rate: 0.2` → how fast to learn (lower = more careful)

### `emotion_detection/dataset.py`
- Downloads tweets from the internet
- Keeps only happy/sad tweets
- Splits into train.csv and test.csv
- Saves to data/raw/

### `emotion_detection/data_preprocessing.py`
- Cleans the text (lowercases, fixes broken data)
- Takes data/raw/* -> data/processed/*

### `emotion_detection/features.py`
- Turns text into numbers (word counts)
- "i love happy" → [1,1,0,1] (counts of each word)
- Takes data/processed/* -> data/features/*

### `emotion_detection/modeling/train.py`
- Puts on the numbers, trains model
- Takes data/features/* -> models/model.pkl

### `emotion_detection/modeling/predict.py`
- Checks how good model is
- Takes models/model.pkl + test data -> metrics.json

---

## DVC Commands (Memorize These)

```bash
dvc repro          # RUN EVERYTHING. THE MAIN EVENT
dvc status         # See if anything needs re-running
dvc repro -n X     # Run just stage X (replace X with stage name)
```

---

## What Each Folder Contains

```
data/
├── raw/           -> train.csv, test.csv (after dataset.py runs)
├── processed/     -> train.csv, test.csv (after data_preprocessing.py runs)
└── features/      -> train_bow.csv, test_bow.csv (after features.py runs)

models/
└── model.pkl      -> trained model

metrics.json        -> how good it is

requirements.txt    -> packages to install
params.yaml         -> knobs to tweak
README.md           -> project info
```

---

## Dumb AF Flow Chart

```
TWITTER DATA
  (from internet)
      ↓
dataset.py
  (download, filter to happy/sad)
      ↓
data/raw/train.csv + test.csv
      ↓
data_preprocessing.py
  (lowercase, clean)
      ↓
data/processed/train.csv + test.csv
      ↓
features.py
  (turn text into word counts)
      ↓
data/features/train_bow.csv + test_bow.csv
      ↓
train.py
  (build model)
      ↓
models/model.pkl
      ↓
predict.py
  (check accuracy)
      ↓
metrics.json
```

---

## What Do Metrics Mean?

```json
{
    "accuracy": 0.75,   // 75% correct overall. GOOD IF > 0.70
    "precision": 0.70,  // When we say "sad", 70% we're right
    "recall": 0.83,     // We catch 83% of actual sad tweets
    "auc": 0.84         // 84% chance we can tell happy vs sad
}
```

**Good model = all numbers close to 1.0**

---

## Common Dumb Mistakes

| Mistake | Fix |
|---------|-----|
| "python: can't open file" | Wrong folder! cd to where dvc.yaml is |
| "ModuleNotFoundError" | Run `pip install -r requirements.txt` |
| "Directory does not exist" | Run `dvc repro` again, it creates dirs |
| "File already staged" | Run `git status` then `git reset PATH` |

---

## The Only Git Commands You Need

```bash
git status         # See what changed
git add .          # Stage all new files (usually DON'T do this to data/*)
git commit -m "msg" # Save your changes
```

**DON'T ADD DATA TO GIT:**
- `data/` folder → DVC handles this
- `models/model.pkl` → DVC handles this
- `metrics.json` → DVC handles this

---

## If You're Really Dumb AF

Just run these commands:

```bash
# Step 1: Install stuff
pip install -r requirements.txt

# Step 2: Run pipeline
dvc repro

# Step 3: Check results
type metrics.json    # Windows
cat metrics.json     # Linux/Mac

# Done. You're a data scientist now.
```