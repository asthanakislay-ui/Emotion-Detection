# Cookiecutter Template Initialization — Emotion-Detection

## Overview

This document details every question asked when initializing a **cookiecutter** template project called `emotion_detection`, along with their significance, use cases, and how choices differ across projects.

---

## 1. Project Name

- **Question:** `project_name (project_name): Emotion-Detection`
- **Significance:** Defines the public-facing name of the entire project. It appears in:
  - Package metadata (`pyproject.toml` → `name = "emotion_detection"`)
  - Directory structure under `PROJ_ROOT / "emotion_detection"`
  - CLI command registration (typer)
  - Documentation pages on MkDocs
- **How it differs per project:** Each cookiecutter project gets its own unique project name. For example, another MLOps learning project might be named `sentiment-analysis` or `text-classification`. This field drives all downstream branding, README titles, and module imports.
- **Typical value:** `Emotion-Detection`

---

## 2. Repository Name

- **Question:** `repo_name (emotion-detection): Emotion-Detection`
- **Significance:** Identifies the source repository. Used by tools like Git to locate the upstream repo, and may affect:
  - Dependency resolution (pip resolves against the repo)
  - PR templates and issue references
  - Cross-references between branches/tags
- **Note:** In this case both `project_name` and `repo_name` are `Emotion-Detection`.
- **Difference across projects:** Even if two projects share a name, they can come from different repos (e.g., one uses `emotion-detection` on GitHub, another clones a fork). Always match them exactly.

---

## 3. Module Name

- **Question:** `module_name (emotion_detection):`
- **Significance:** The Python package/subdirectory name under which code lives. Determines import paths (`from emotion_detection import ...`).
- **Options typically include:** `emotion_detection`, `emotion`, etc.
- **In this project:** `emotion_detection` (matches the directory name).

---

## 4. Author Name

- **Question:** `author_name (Your name (or your organization/company/team)): Kislay Asthana`
- **Significance:** Required author attribution. Appears in:
  - `authors` list in `pyproject.toml`
  - Code comments and documentation
  - License headers
- **Why it matters:** Ensures proper credit and helps maintain authorship records. Use your real name or team/organization.

---

## 5. Description

- **Question:** `description (A short description of the project.): This is a MLOps learning project using cookicutter template.`
- **Significance:** A human-readable summary shown on the project landing page and in the README. Helps new contributors understand the purpose quickly.
- **Customize freely.** For Emotion-Detection: *"This is a MLOps learning project using cookiecutter template."* or something more specific about training emotion detection models.

---

## 6. Python Version Number

- **Question:** `python_version_number (3.10): Select dataset_storage [1/2/3/4] (1):`
- **Clarification needed:** The prompt lists several sections. Here's the full breakdown:

  | Section | Options | User Choice |
  |---|---|---|
  | Dataset storage | 1=none, 2=azure, 3=s3, 4=gcs | **1 (none)** |
  | Environment manager | 1=virtualenv … 7=none | **2 (conda)** |
  | Dependency file | 1=requirements.txt … 5=Pipfile | **1 (requirements.txt)** |
  | Pydata packages | 1=none, 2=basic | **2 (basic)** |
  | Testing framework | 1=none, 2=pytest, 3=unittest | **2 (pytest)** |
  | Linting & formatting | 1=ruff, 2=flake8+black+isort | **1 (ruff)** |
  | Open source license | 1=No license, 2=MIT, 3=BSD-3-Clause | **2 (MIT)** |
  | Docs site | 1=mkdocs, 2=none | **1 (mkdocs)** |
  | Include code scaffold | 1=Yes, 2=No | **1 (Yes)** |

- **Significance:** Controls runtime compatibility, data architecture, dependency isolation strategy, and toolchain choice.
- **Impact:** Conda (option 2) creates an isolated environment via Anaconda/Miniconda, ensuring reproducible builds. Ruff (option 1) vs flake8/black/isort (option 2) changes linting setup entirely.

---

## 7. Environment Manager Selection

- **Question:** `environment_manager (emotion_detection): Choose from [1/2/3/4/5/6/7] (1): 2`
- **Option 2 = conda**
- **Significance:** Controls how dependencies are installed. Options:
  - 1 = virtualenv
  - 2 = **conda** ← chosen
  - 3 = pipenv
  - 4 = uv
  - 5 = pixi
  - 6 = poetry
  - 7 = none
- **Impact:** Conda creates an isolated environment managed via Anaconda/Miniconda. This affects reproducibility and dependency isolation.

---

## 8. Dependency File Selection

- **Question:** `dependency_file (emotion_detection): Choose from [1/2/3/4/5] (1):`
- **Option 1 = requirements.txt**
- **Significance:** Specifies the dependency manifest format. Common choices:
  - `requirements.txt` — plain text, simple
  - `pyproject.toml` — modern PEP 518/621 standard
  - `environment.yml` — conda-style
  - `Pipfile` — Pipenv
  - `pixi.toml` — Pixi config
- **In this project:** `1` → `requirements.txt`

---

## 9. Pydata Packages Selection

- **Question:** `pydata_packages (1 - none / 2 - basic)`
- **Significance:** Whether to add third-party data science libraries. Options:
  - 1 = none
  - 2 = basic
- **In this project:** `2` → `basic`

---

## 10. Testing Framework Selection

- **Question:** `testing_framework (1 - none / 2 - pytest / 3 - unittest)`
- **Significance:** Which test runner to configure. Pytest is preferred for modern Python projects; unittest is built-in but older.
- **In this project:** `2` → `pytest`

---

## 11. Linting & Formatting Tool

- **Question:** `linting_and_formatting (1 - ruff / 2 - flake8+black+isort)`
- **Significance:** Code quality enforcement. Ruff is fast and integrates well with modern Python; flake8+black+isort is the traditional trio.
- **In this project:** `1` → `ruff`

---

## 12. Open Source License

- **Question:** `open_source_license (1 - No license file / 2 - MIT / 3 - BSD-3-Clause)`
- **Significance:** Licensing choice for the project. Important for legal compliance and contributor expectations.
- **In this project:** `2` → `MIT`

---

## 13. Documentation Site

- **Question:** `docs (1 - mkdocs / 2 - none)`
- **Significance:** Whether to generate documentation pages via MkDocs. If `1`, it will produce a `mkdocs` site.
- **In this project:** `1` → `mkdocs`

---

## 14. Include Code Scaffold

- **Question:** `include_code_scaffold (1 - Yes / 2 - No)`
- **Significance:** Whether to automatically generate boilerplate code files (e.g., `__init__.py`, config modules, feature files).
- **In this project:** `1` → `Yes`

---

## How These Choices Differ Across Projects

| Choice | What it controls | Why it varies |
|---|---|---|
| **Project name** | Branding & directory identity | Unique per project; changes URL slugs, README titles |
| **Repo name** | Upstream source reference | Different repos can share names; must match exactly |
| **Module name** | Import path & package layout | Must match the actual Python package name |
| **Author name** | Attribution & authorship record | Legal requirement; personal vs org vs team |
| **Description** | Public overview | Free-form; should reflect project scope |
| **Python version** | Runtime compatibility | Ties to supported Python versions; `~=3.10.0` locks to 3.10.x series |
| **Dataset storage** | Where raw data lands (local, Azure Blob, S3, GCS) | Data architecture decision; cloud vs local storage |
| **Environment manager** | Dependency installation method (conda, venv, pipenv…) | Isolation strategy; conda gives best reproducibility |
| **Dependency file** | Manifest format (txt, pyproject, env.yml…) | Preference for build system integration |
| **Pydata packages** | Third-party data-science libs | Adds ecosystem support; "basic" adds common ones |
| **Testing framework** | Test runner (pytest, unittest, none) | CI pipeline choice; pytest is modern standard |
| **Linting tool** | Code style enforcement (ruff, flake8/black/isort) | Quality gate; ruff is faster and more modern |
| **License** | Legal openness (MIT, BSD-3-Clause, none) | Compliance & contributor terms |
| **Docs site** | Documentation generation (mkdocs) | Optional; enables hosted docs |
| **Code scaffold** | Auto-generated starter files | Speeds up project setup |

### Key Differences Per Project

- **Conda vs pipenv vs uv**: Choosing conda (option 2 here) means you'll use `conda create --name emotion-detection python=3.10` as defined in `Makefile`'s `create_environment` target. Other managers would change this step entirely.
- **Ruff vs flake8/black/isort**: Switching to flake8+black+isort requires installing those three tools instead of ruff.
- **Pyproject.toml vs requirements.txt**: Using `pyproject.toml` (option 2) aligns with modern PEP 621 packaging and removes the need for a separate `requirements.txt`.
- **MIT vs BSD-3-Clause**: License choice affects distribution channels and legal review processes.
- **mkdocs vs none**: Enables a hosted documentation site; without it, docs live only locally.

---

## Quick Reference Table

```
1. Project Name          → Emotion-Detection
2. Repo Name             → Emotion-Detection
3. Module Name           → emotion_detection
4. Author Name           → Kislay Asthana
5. Description           → [custom]
6. Python Version        → 3.10
7. Dataset Storage       → [1/2/3/4]   (user picked 1 = none)
8. Environment Manager   → 2 (conda)
9. Dependency File       → 1 (requirements.txt)
10. Pydata Packages      → 2 (basic)
11. Testing Framework    → 2 (pytest)
12. Linting              → 1 (ruff)
13. License              → 2 (MIT)
14. Docs                 → 1 (mkdocs)
15. Code Scaffold        → 1 (Yes)
```
