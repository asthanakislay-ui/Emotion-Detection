# Environment Setup & Usage Guide

Everything you need to set up, reproduce, and run this MLOps pipeline from scratch.
Written for future reference — assume you forgot everything.

---

## 1. The Big Picture

This project has **two kinds of files** that need managing:

| Kind | Tool | Files |
|------|------|-------|
| Code + config | **Git** | `emotion_detection/`, `dvc.yaml`, `params.yaml`, `*.md` |
| Data + models + metrics | **DVC** | `data/`, `models/model.pkl`, `metrics.json` |

**Git** never stores the big data files. **DVC** does. That's why `.gitignore` has `data/`, `models/`, `metrics.json` in it.

---

## 2. Fresh Machine Setup (The Full Path)

If you clone this repo onto a brand new machine, you do **four things in order**:

```powershell
# 1. Get the code
git clone https://github.com/asthanakislay-ui/Emotion-Detection.git
cd Emotion-Detection

# 2. Create the Python environment (exact package versions)
conda deactivate                          # must NOT have mlo_env active
conda env create -f environment.yml

# 3. Activate it
conda activate mlo_env

# 4. Run the pipeline
dvc repro
```

That's it. Step 4 regenerates every data file, trains the model, and writes `metrics.json`.

---

## 3. `environment.yml` vs `requirements.txt`

Both exist. Here's the difference and when to use which:

| | `environment.yml` | `requirements.txt` |
|--|---|---|
| Tool | `conda` | `pip` |
| Contains | Python version, **conda** packages, **pip** packages | Python packages only |
| Command to build | `conda env create -f environment.yml` | `pip install -r requirements.txt` |
| Best for | Full environment reproduction | Quick lightweight install |

**Why `requirements.txt` is short in this project:**
It only lists `loguru, mkdocs, pip, python-dotenv, ruff, tqdm, typer, -e .`
It does **not** list `pandas`, `scikit-learn`, or `numpy` — because those came from conda, not pip.

**⚠️ This means `pip install -r requirements.txt` alone will NOT work.** You'd get `ModuleNotFoundError: No module named 'pandas'`. Use `environment.yml` (conda) as the primary path.

---

## 4. Important Commands to Know

### Conda (environment management)
```powershell
conda deactivate                   # leave current environment (MUST do before creating)
conda env create -f environment.yml  # build environment from file
conda activate mlo_env             # enter the environment
conda deactivate                   # leave it again
conda env list                     # see all environments
conda env export --no-builds > environment.yml   # regenerate the file after adding packages
```

**Three export flags — important distinction:**

| Command | What it writes |
|---|---|
| `conda env export` | Everything, **including build hashes** (`py310haa95532_0`) |
| `conda env export --no-builds` | Same but **no build hashes** — portable across OS |
| `conda env export --from-history` | Only packages **you explicitly installed** — cleanest, may miss transitive deps |

**Always regenerate with `--no-builds`.** Build hashes are Windows-specific compilation fingerprints — if you recreate on Mac/Linux, `conda env create` will fail with unsolvable conflicts because no `osx-64` package carries a `win-64` hash.

### DVC (pipeline execution)
```powershell
dvc repro                    # run whole pipeline (or skip unchanged stages)
dvc repro -n feature_engg    # run only ONE stage (by name from dvc.yaml)
dvc status                   # see if anything needs re-running
dvc dag                      # visualize the stage dependency graph
dvc params diff              # compare params.yaml against the last run
dvc metrics show             # display current metrics
dvc metrics diff             # compare metrics against previous run
dvc remote list              # show configured DVC storage remote
dvc push                     # upload data/model to remote
dvc pull                     # download data/model from remote
```

### Git (code versioning)
```powershell
git status                   # see what changed
git diff                     # see exact changes
git add .                    # stage everything (safe: .gitignore blocks data/models)
git commit -m "message"      # save changes
git push                     # publish to GitHub
```

---

## 5. The Pipeline Stages (recap)

Run `dvc repro` and this happens automatically:

| # | Stage | Command run | Reads | Writes |
|---|-------|-------------|-------|--------|
| 1 | `data_ingestion` | `python emotion_detection/dataset.py` | GitHub URL, `params.yaml:test_size` | `data/raw/train.csv`, `data/raw/test.csv` |
| 2 | `data_preprocessing` | `python emotion_detection/data_preprocessing.py` | `data/raw/`, dataset.py | `data/processed/train.csv`, `test.csv` |
| 3 | `feature_engg` | `python emotion_detection/feature_engg.py` | `data/processed/` | `data/features/train_bow.csv`, `test_bow.csv` |
| 4 | `model_building` | `python emotion_detection/modeling/train.py` | `data/features/`, `params.yaml` | `models/model.pkl` |
| 5 | `model_eval` | `python emotion_detection/modeling/predict.py` | `models/model.pkl`, test features | `metrics.json` |

**Note:** `dvc.yaml` calls `feature_engg.py` (the old scaffold file). Both `feature_engg.py` and `features.py` exist and are near-duplicates. `features.py` is the one with the happiness/sadness filtering + label encoding that the pipeline actually needs. See section 8.

---

## 6. Package Versions Used (verified 2026-11-30 from `mlo_env`)

These are the versions that were actually installed and working:

| Package | Version | Why it matters |
|---------|---------|----------------|
| python | 3.10.22 | Base runtime |
| numpy | 1.26.4 | Numerical ops |
| pandas | 2.3.3 | Data loading/saving |
| **scikit-learn** | **1.7.2** | CountVectorizer, GradientBoostingClassifier, metrics |
| scipy | 1.15.3 | sklearn dependency |
| joblib | 1.6.0 | Model save/load |
| nltk | 3.10.4 | Installed, **not used** in current pipeline |
| loguru | 0.8.0 | Logging |
| pyyaml | 6.0.4 | Reading params.yaml |
| python-dotenv | 1.2.4 | Loading .env |
| tqdm | 4.70.1 | Progress bars |
| typer | 0.29.1 | CLI (used by plots.py) |
| colorama | 0.4.6 | Windows terminal colors |

**⚠️ The `scikit-learn` version is the risky one.** See section 7.

---

## 7. sklearn Version Traps (already fixed in this codebase)

If you ever upgrade or downgrade sklearn, these will break:

**Trap 1 — `average='binary'` removed in newer sklearn:**
```python
# ❌ Broken (older sklearn)
precision_score(y_test, y_pred, average='binary')

# ✅ Fixed (current code in predict.py)
precision_score(y_test, y_pred, average=None)[1]
```
`average=None` returns an array `[class0_score, class1_score]`, so `[1]` picks the positive class (happiness=1).

**Trap 2 — `roc_auc_score` needs `multi_class` for non-binary proba:**
```python
# ❌ Broken
roc_auc_score(y_test, pos_proba)

# ✅ Fixed (current code in predict.py)
roc_auc_score(y_test, pos_proba, multi_class="ovr")
```
`"ovr"` = One-vs-Rest, which is correct for binary.

---

## 8. Known Issue: `feature_engg.py` vs `features.py`

You have two nearly identical files:

| File | Status |
|------|--------|
| `emotion_detection/features.py` | ✅ **Correct one** — filters to happiness/sadness, label-encodes |
| `emotion_detection/feature_engg.py` | ⚠️ Duplicate, missing the filtering/encoding |

But `dvc.yaml` stage `feature_engg` runs:
```yaml
cmd: python emotion_detection/feature_engg.py
```

**This mismatch hasn't caused problems** because `data_preprocessing.py` already outputs data that's already filtered and label-encoded (dataset.py did it in stage 1). So the extra filtering in `features.py` is a no-op on already-filtered data.

**If you want to clean this up**, point `dvc.yaml` at `features.py` and delete `feature_engg.py`. But don't do it mid-experiment — it changes `deps` and DVC will re-run everything.

---

## 9. DVC Remote Configuration

Your DVC remote is currently a placeholder:
```
storage = /path/to/dvc_learning-storage
```

`/path/to/` is **not a real directory**. This means `dvc push` and `dvc pull` will fail.

**To make DVC sharing actually work**, point it somewhere real:
```powershell
dvc remote add -d storage D:\dvc_storage        # local folder on this machine
# or a real remote:
dvc remote add -d storage s3://my-bucket/emotion-detection
dvc push
```

**To make it portable for others**, a path like `../dvc_storage` (relative to repo) works when they clone it alongside the storage folder.

---

## 10. What's Git-Tracked vs DVC-Tracked

**Git tracks (in repo, on GitHub):**
- All `.py` files in `emotion_detection/`
- `dvc.yaml`, `dvc.lock`, `params.yaml`
- `requirements.txt`, `environment.yml`, `pyproject.toml`
- `.gitignore`, `.dvcignore`, `.dvc/config`
- `models/.gitignore`, `models/.gitkeep` (placeholder files)
- All `notes/*.md`

**DVC tracks (regenerated by `dvc repro`, not in git):**
- `data/raw/`, `data/processed/`, `data/features/`
- `models/model.pkl`
- `metrics.json`

**Yes, `metrics.json` and `models/.gitignore` currently appear in git output** from earlier history — they were committed before `.gitignore` was corrected. If you want them gone from git history entirely, that requires a history rewrite (`git filter-repo`), which is optional and not recommended mid-project.

---

## 11. `.gitignore` — What's In It and Why

Current contents:

| Pattern | Why |
|---------|-----|
| `.DS_Store` | macOS finder metadata |
| `__pycache__/`, `*.py[cod]` | Compiled bytecode — regenerated every run |
| `.env` | **Secrets** — never commit |
| `.venv`, `env/`, `venv/`, `mlo_env/` | Virtual environments — huge, machine-specific |
| `data/` | DVC tracks this |
| `models/` | DVC tracks this |
| `metrics.json` | DVC tracks this as a metrics file |
| `.vscode/`, `.idea/` | Editor preferences |
| `.ruff_cache/` | Linter cache |
| `/site`, `docs/site/` | mkdocs build output |
| `.dvc/cache/`, `.dvc/tmp/`, `.dvc/lock` | DVC's internal working state |
| `dist/`, `build/`, `*.egg-info/` | Python package build artifacts |

**DVC also auto-creates `.gitignore` files inside tracked dirs.** For example `models/.gitignore` contains `/model.pkl` — that's DVC's doing, not yours.

---

## 12. Reference: Expected `metrics.json`

Approximate values after a successful `dvc repro` (your sklearn 1.7.2, compared to the original ml-pipeline-demo target):

| Metric | Your value | Demo target | Meaning |
|--------|-----------|-------------|---------|
| accuracy | ~0.75 | 0.7390 | % of all tweets classified correctly |
| precision | ~0.70 | 0.6954 | When model says "happy", how often correct |
| recall | ~0.83 | 0.8342 | Of all actual "happy" tweets, how many caught |
| auc | ~0.84 | 0.8241 | Overall happy-vs-sad separation ability |

**If your numbers land near these, the pipeline reproduced correctly.** If they're wildly off, check `params.yaml` hasn't drifted and that you're on sklearn 1.7.2.