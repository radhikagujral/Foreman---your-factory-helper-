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

AI4I is a synthetic dataset designed to reflect real milling-machine data. Say so honestly.

ype: product quality variant (L, M, H), not the machine
• Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]: the sensor readings
• Machine failure: the label (1 = failed)
• TWF, HDF, PWF, OSF, RNF: which failure type happened (tool wear, heat dissipation, power, overstrain, random)