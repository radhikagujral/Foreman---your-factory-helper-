# Foreman: final change sheet

Tested on a copy of your project with your real CSV, SOPs and trained model: **145 automated tests pass**
(run `pytest -q`). The language model was replaced by a scripted fake for testing, so the real answers
from Gemma still come from `python evals/eval_agent.py`.

## Apply

```bash
cd ~/Documents/Factory_machine_LLM
git status                                   # commit or stash anything you changed yourself first
unzip -o ~/Downloads/foreman_final_update.zip -d .
chmod +x run_dashboard.sh run_monitor.sh
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                    # expect: 145 passed
git diff --stat                              # see exactly what changed
```

## What changed, and which problem each change prevents

| File | Change | Problem it prevents |
| --- | --- | --- |
| `foreman/db.py` | Connections close after `with get_conn()`; wait up to 30 s if another process is writing | Leaked connections in the dashboard and monitor; "database is locked" when the dashboard, monitor and MCP server run together |
| `foreman/config.py` | Loads `.env` from the project folder, not the current folder; defaults to local Ollama (`gemma4:e4b` at `localhost:11434`) if a setting is missing | Settings missing when started from Claude Desktop or from `evals/`; a fresh clone without `.env` crashing |
| `foreman/answer.py` | Gives the OpenAI client a placeholder key when none is set | `OpenAIError: Missing credentials` on import for anyone who clones the repo (found by testing a clean copy) |
| `foreman/simulate.py` | `inject_fault(machine, kind)` with 4 fault types (power, overstrain, heat, tool wear), each checked against your model; clear error for an unknown machine or type; `reset_factory()` (also `python -m foreman.simulate --reset`); no longer creates the old `work_orders` layout | "Every failure is a power failure"; a crash on an unknown machine; Reset factory leaving old work orders, so the monitor's 8-hour cooldown silently skipped machines after a reset |
| `foreman/model.py` | Clear message if the model file is missing; results are plain Python types | A confusing crash before training; numpy values breaking JSON |
| `foreman/tools.py` | `get_sop` accepts `SOP-03`, `sop 3`, `SOP03`, `3` | Tool errors when the model writes the id differently |
| `foreman/agent.py` | Safety check only fires on real safety requests (bypassing a feed rate override is fine, bypassing an interlock is not); parts note moved to the end so a safety refusal stays on top; arguments that aren't a JSON object become a tool error; the nudge only applies to short "let me check…" replies; an empty answer becomes `""` | Normal questions refused; the safety refusal pushed below a parts note; a crash in the eval when the model sends a list instead of an object; a long final answer being nudged; `None` answers |
| `foreman/workflow.py` | A run is listed as `starting` before it begins; a crash in any step marks the run `needs_manual_review` instead of raising; resuming a run that isn't waiting returns an error instead of crashing; 30 s lock wait; connections close | Duplicate workflows for the same machine; the monitor dying on one bad machine; dashboard crashes on a double click |
| `foreman/monitor.py` | Skips a machine whose last run failed in the past 30 minutes; the loop keeps running after an error | Retrying every scan while Ollama is down; the monitor stopping on a temporary error |
| `app/dashboard.py` | Setup check with a plain-English message (no model or no plant yet); fault type picker; Reset factory uses `reset_factory()` and clears the chat; supervisor name and rejection reason checked before anything runs; friendly message if Ollama is down; monitor errors shown instead of crashing | A blank or crashed page on first run; edits saved but approval failing for a missing name; tracebacks when Ollama isn't running |
| `evals/eval_agent.py` | Backup and restore with SQLite's own backup (safe while files are open); restores your data first if a previous eval was killed; rebuilds the plant in-process; finds `foreman` without `pip install -e .` | Losing your work orders if an eval was stopped half-way; "No module named foreman" |
| `evals/eval_rag.py`, `evals/inspect_chunks.py` | Find `foreman` from any folder | "No module named foreman" (the error you hit with `eval_rag.py`) |
| `run_dashboard.sh` | Works from any folder and activates the venv itself | Starting it from the wrong folder or without the venv |
| `run_monitor.sh` (new) | `./run_monitor.sh` starts the monitor (every 60 s; `./run_monitor.sh 300` for 5 min) | Remembering the long command |
| `requirements.txt`, `pyproject.toml` | Added `langgraph`, `langgraph-checkpoint-sqlite` (they were missing), plus pandas, numpy, scikit-learn, joblib; removed a duplicate `streamlit` line | A fresh install failing to import the workflow |
| `.gitignore` | Ignores `data/workflows.db-*`, eval backups and `.pytest_cache/` | SQLite side files getting committed (a `workflows.db-wal` was) |
| `pytest.ini` (new) | Hides the harmless PyMuPDF warnings | Noisy test output |
| `tests/` (4 new files + `conftest.py`) | 131 new tests on a temporary database (your data is never touched) | Regressions: every bug fixed so far now has a test |

## What the tests cover

- **Plant and model:** starts with no `.env`; 12 machines and 3 models; every fault type detected on every model; reset really cleans up; unknown machines; missing model file.
- **Tools:** SOP ids in any form, bad ids, part fit and stock, SQL-injection-style input, history cap, ranking.
- **Agent loop:** unknown tools, broken JSON, wrong argument names, tools that crash, excluded tools, empty and `None` answers, runaway loops, nudging (once, and only for short replies), tool results labelled as data.
- **Guardrails:** 7 unsafe requests always refused; clear refusals left alone; 5 normal questions not refused; made-up part numbers removed; machine models and SOP ids kept.
- **Workflow:** noise, approve, reject (reason required), edit, bad edit, unknown action, Ollama down, crash inside a step, bad JSON from the model, unique run ids, a paused run surviving a restart.
- **Monitor:** one workflow per alert, no duplicates after approval or rejection (the bug you hit), a new problem after the cooldown, failed-run backoff, chat-drafted orders counted.
- **Work orders:** old table layout replaced only when empty and never deleted otherwise, input cleanup, unknown parts, edit rules, SOP-07 priorities.
- **MCP server:** tool list (no approve), valid JSON, errors, draft-then-reserve rules, audit log, resource, and the real server started over stdio like Claude Desktop does.
- **Dashboard:** loads, fault types, reset, monitor then approve (name and reason checks), edit and approve, chat, Ollama down, missing setup.
- **Eval script:** restores your data after a run, after a crash and after a killed run; scoring helpers; scenario file.

## Not covered by these tests (and why)

- **The real Gemma answers:** the tests use a scripted model; run `python evals/eval_agent.py` for real quality numbers.
- **Real manual search (embeddings and re-ranker):** replaced by a keyword search in tests; `python evals/eval_rag.py` covers it.
- **The macOS OpenMP crash:** it can't happen on the Linux test machine. The fix (`OMP_NUM_THREADS=1` and importing XGBoost first) is in every entry point.
- **Safari showing a blank page:** a browser issue, not a code issue; use Chrome.
- **"while it's running" questions:** the safety check treats any request to work on a running machine as unsafe, so a harmless one ("can I check the coolant level while it's running?") also gets the safety note. That's deliberately cautious.
