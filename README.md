# Foreman

An LLM assistant for factory machines, intended to answer questions from machine manuals, safety documents and SOPs.

**Status:** early setup. Configuration and the database connection are in place; the rest is still to be built.

## Setup

Requires Python 3.13 or later. From the project root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
```

Then fill in `.env`:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Your OpenAI API key |
| `LLM_MODEL` | Name of the OpenAI model to use |

Some folders are not in git, so create them after cloning:

```bash
mkdir -p models data/raw data/docs/{manuals,safety,sops}
```

## Documents

Manuals and safety documents are not in git. Add your own copies to `data/docs/manuals/` and `data/docs/safety/`.

## Layout

| Path | Contents |
| --- | --- |
| `foreman/` | Core package: configuration and database access |
| `app/` | User interface |
| `evals/` | Evaluations |
| `notebooks/` | Exploration |
| `data/raw/` | Raw data |
| `data/docs/` | Manuals, safety documents and SOPs |
| `models/` | Trained models (not in git) |

## Dependencies

Direct dependencies are listed in `pyproject.toml`; `requirements.txt` pins exact versions of everything. After adding a package to `pyproject.toml`, install it and refresh the pins:

```bash
pip install -e .
pip freeze --exclude-editable > requirements.txt
```


## Failure prediction model

**Data:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/) (UCI), a synthetic
dataset of 10,000 milling-machine readings, ~3.4% of which are failures. Rows are spread across
12 simulated machines (M-01 to M-12) with 10-minute timestamps.

**Features:** air and process temperature, rotational speed, torque, tool wear, product quality
(one-hot), plus three engineered features that match known failure mechanisms:
- `temp_diff` (process − air temperature) for heat dissipation failures
- `power_w` (torque × angular speed) for power failures
- `wear_x_torque` for overstrain failures

The failure-type flags (TWF, HDF, PWF, OSF, RNF) are **excluded** from the features, because they
describe the failure itself and would leak the answer.

**Approach:**
- Stratified 60/20/20 train/validation/test split.
- Failures are rare, so models are compared on **PR-AUC**, not accuracy.
- Class imbalance is handled with `scale_pos_weight` (XGBoost) and `class_weight="balanced"` (baseline).
- The alert threshold is chosen on the **validation** set: the highest precision while keeping
  recall ≥ 85%, because a missed breakdown costs far more than an extra inspection.
- A second model (random forest, trained on failure rows only) predicts the likely failure type.

**Results (test set):**

| Model | PR-AUC |
| --- | --- |
| Logistic regression (baseline) | 0.448 |
| **XGBoost** | **0.864** |

| Alert threshold | Precision | Recall |
| --- | --- | --- |
| 0.068 | 0.39 | 0.88 |

Failure-type classifier: 0.936 accuracy (5-fold cross-validation).

**Limitations:** synthetic data; each reading is treated independently (no time-series features
yet); random split rather than time-based; predicted risk scores are not calibrated probabilities.

