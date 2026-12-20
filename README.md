# Foreman: Factory Maintenance Copilot

A maintenance copilot for a CNC machining plant. It predicts which machines are likely to fail,
explains the likely cause, and answers troubleshooting questions from equipment manuals and SOPs
with citations. Later milestones add a tool-calling diagnosis agent that drafts work orders for
supervisor approval.

> **Status:** in progress. Done: simulated factory data, failure-prediction model, document
> ingestion pipeline. Next: hybrid retrieval, cited answers, diagnosis agent, approval dashboard.

## How it works

1. **Sensor data → failure model:** an XGBoost model scores each machine's latest reading for
   failure risk and likely failure type.
2. **Documents → RAG:** manuals, safety guides and SOPs are parsed, chunked, embedded and stored
   in Chroma, with a BM25 keyword index alongside.
3. **(Coming next)** An LLM agent combines sensor history, the model's prediction and cited manual
   passages to diagnose problems and draft work orders that a supervisor approves.

## Project structure

```
foreman/            Python package
  config.py         paths and settings
  db.py             SQLite connection helper
  simulate.py       builds the simulated factory (12 machines, sensor readings, spare parts)
  model.py          trains the failure model and serves predict_failure_risk()
  store.py          Chroma collection and embedding model
  ingest.py         document ingestion: parse, clean, chunk, embed, store, BM25 index
data/
  raw/              AI4I dataset (download separately)
  docs/manifest.csv catalogue of every document in the RAG
  docs/sops/        synthetic SOPs written for this project
  docs/manuals/     public equipment manuals (not committed, see Documents)
  docs/safety/      public OSHA guides (not committed, see Documents)
evals/              inspection and evaluation scripts
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env        # then add your API key
```

On macOS, XGBoost needs OpenMP: `brew install libomp`.

1. Download the AI4I dataset (see below) into `data/raw/ai4i2020.csv`.
2. Download the documents listed under **Documents** into `data/docs/manuals/` and
   `data/docs/safety/`, using the file names in `data/docs/manifest.csv`.
3. Run:

```bash
python -m foreman.simulate     # build the simulated factory in SQLite
python -m foreman.model        # train and save the failure model
python -m foreman.ingest       # ingest documents into Chroma + BM25
```
### Running with a free local model (Ollama)
1. Install Ollama: `brew install ollama`, then `ollama serve` (or `brew services start ollama`)
2. Pull a model: `ollama pull gemma4:e4b`
3. Copy `.env.example` to `.env`. The code uses Ollama's OpenAI-compatible endpoint,
   so switching to OpenAI or another provider only means changing `.env`.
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

## Documents

The RAG knowledge base has 15 documents, catalogued in `data/docs/manifest.csv`.

**Third-party documents (not included in this repo):** these are copyrighted by their publishers,
so they are gitignored. Download them from the links below and save them under the file names in
the manifest.

| Document | Type | Link |
| --- | --- | --- |
| Haas Mill Operator's Manual (NGC, 2025) | Manual | <link> |
| Haas Lathe Operator's Manual (NGC, 2025) | Manual | <link> |
| Tormach 1500MX Operator's Manual | Manual | <link> |
| Grizzly G0935 Mill/Drill Owner's Manual | Manual | <link> |
| Dynomax Spindle Manual | Manual | <link> |
| FUCHS Coolant Management Guide | Manual | <link> |
| OSHA 3120: Control of Hazardous Energy (Lockout/Tagout) | Safety | [osha.gov](https://www.osha.gov/sites/default/files/publications/OSHA3120.pdf) |
| OSHA 3170: Safeguarding Equipment and Protecting Employees from Amputations | Safety | [osha.gov](https://www.osha.gov/Publications/osha3170.pdf) |

**Synthetic SOPs (included):** the seven SOPs in `data/docs/sops/` were written for this project.
They describe procedures for the simulated plant (tool wear, heat dissipation, power failure,
overstrain, lockout/tagout, coolant maintenance, work-order priority). Their warning limits mirror
the failure rules in the AI4I dataset, so the RAG and the model describe failures consistently.
They are **not** real safety procedures.

**Fictional machine models:** the plant's machines (VM-200, VM-350, HM-500) are fictional. For
realism, each is mapped to a real public manual: VM-200 → Tormach 1500MX, VM-350 → Haas mill,
HM-500 → Grizzly G0935. The Haas lathe manual is tagged `cnc_lathe` and is excluded by metadata
filters for questions about the plant's milling machines.

## Ingestion and chunking

`python -m foreman.ingest` reads the manifest and, for each document:

1. computes a SHA-256 hash and **skips unchanged files** (incremental ingestion; deleted documents
   are removed from the index)
2. converts PDFs to Markdown page by page with `pymupdf4llm`, keeping headings and tables
3. removes noise: copyright footers, picture-callout text, legal and warranty pages, and
   tables of contents
4. splits by Markdown headings (six levels), carrying the last heading across page breaks, then
   into pieces of up to 1,200 characters with 150 characters of overlap
5. prefixes each chunk with its document title and section path before embedding
   (`BAAI/bge-small-en-v1.5`), and stores text, vector and metadata in Chroma
6. rebuilds a BM25 keyword index for hybrid search

**Chunk cleaning results** (measured with `evals/inspect_chunks.py`):

| Metric | Before cleaning | After cleaning |
| --- | --- | --- |
| Total chunks | 3,670 | 4,748 |
| Chunks with no section heading | 2,443 (67%) | 5 (0.1%) |
| Table-of-contents chunks | 73 | 0 |
| Average chunk length | – | 563 characters |

Total chunks went up because splitting on six heading levels produces smaller, single-topic sections.

## Limitations

- The sensor data is synthetic, and the factory is simulated.
- Readings are treated independently (no time-series features); the split is random, not time-based.
- Predicted risk scores are not calibrated probabilities.
- The SOPs are synthetic and must not be used as real safety guidance.

## Roadmap

- [x] Simulated factory and failure-prediction model
- [x] Document ingestion with chunk cleaning
- [ ] Hybrid retrieval (vector + BM25) with re-ranking, and RAG evaluation
- [ ] Cited answers from manuals
- [ ] Tool-calling diagnosis agent
- [ ] Work-order drafting with supervisor approval (dashboard)
- [ ] MCP server, Docker, evals in 



"re-ranking lifted hit at one from 0.68 to 0.84."
 Mode | Hit@1 | Hit@5 |
| --- | --- | --- |
| vector | 0.68 | 0.96 |
| hybrid | 0.68 | 0.92 |
| hybrid_rerank | 0.84 | 1.00 |

**Generation** (local Gemma 4 via Ollama, LLM-as-judge):
- Faithfulness: 0.96 average share of answer claims supported by retrieved passages (25 answerable questions)
- Refusals: 4/4 unanswerable questions correctly answered "Not found in the manuals."
- Caveat: the judge is the same model that generates answers; a separate, stronger judge is on the roadmap.