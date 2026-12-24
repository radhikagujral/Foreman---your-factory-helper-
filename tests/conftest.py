"""Shared test setup.

Every test runs on a temporary copy of the demo plant, so your real database, work orders,
workflow runs and audit log are never touched. The language model is replaced by a scripted
fake (no Ollama needed), and manual search by a simple keyword search over the SOP files.
Your real trained model (models/failure_model.joblib) is used for the predictions.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # avoid the PyTorch/XGBoost OpenMP crash on macOS

import importlib
import json
import re
import shutil
import sqlite3
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Heavy RAG libraries are only needed for real manual search. If one isn't installed
# (e.g. a CI machine), put in a placeholder so the rest of Foreman can still be tested.
for _name, _attrs in {"sentence_transformers": ("SentenceTransformer", "CrossEncoder"),
                      "chromadb": ("PersistentClient",), "pymupdf4llm": ("to_markdown",)}.items():
    try:
        importlib.import_module(_name)
    except Exception:
        _mod = types.ModuleType(_name)
        for _a in _attrs:
            setattr(_mod, _a, lambda *a, **k: (_ for _ in ()).throw(RuntimeError(f"{_name} not installed")))
        sys.modules[_name] = _mod

import xgboost  # noqa: E402,F401  load XGBoost's OpenMP before PyTorch's

import foreman.db as db  # noqa: E402
import foreman.simulate as simulate  # noqa: E402

SOPS = ROOT / "data" / "docs" / "sops"


# ---------- a fresh demo plant for every test ----------

@pytest.fixture(scope="session")
def plant_template(tmp_path_factory):
    path = tmp_path_factory.mktemp("template") / "foreman.db"
    old = db.DB_PATH
    db.DB_PATH = path
    try:
        simulate.main()
    finally:
        db.DB_PATH = old
    return path


@pytest.fixture
def plant(tmp_path, plant_template, monkeypatch):
    """Temporary database + workflow store + audit log + rejected-cases file."""
    import foreman.mcp_server as mcp_server
    import foreman.tools as tools
    import foreman.workflow as workflow

    dbfile = tmp_path / "foreman.db"
    shutil.copy(plant_template, dbfile)
    monkeypatch.setattr(db, "DB_PATH", dbfile)
    monkeypatch.setattr(workflow, "WORKFLOW_DB", tmp_path / "workflows.db")
    monkeypatch.setattr(workflow, "REJECTED_CASES", tmp_path / "rejected_cases.jsonl")
    monkeypatch.setattr(workflow, "_graph", None)
    monkeypatch.setattr(mcp_server, "AUDIT_LOG", tmp_path / "mcp_audit.jsonl")
    monkeypatch.setattr(tools, "search", fake_search)
    yield tmp_path
    workflow._graph = None


def fake_search(query, equipment_type=None, doc_types=None, k=5, mode="hybrid_rerank"):
    """Keyword search over the SOP files, shaped like retrieve.search's results."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    hits = []
    for f in sorted(SOPS.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        score = sum(text.lower().count(w) for w in words)
        hits.append({"id": f.stem, "title": text.splitlines()[0].lstrip("# "), "section": "", "page": 1,
                     "text": text[:1200], "doc_type": "sop", "score": score})
    if doc_types and "sop" not in doc_types:
        return []
    return sorted(hits, key=lambda h: -h["score"])[:k]


# ---------- a scripted stand-in for the language model ----------

class _ToolCall:
    def __init__(self, i, name, args):
        self.id = f"call_{i}"
        self.function = types.SimpleNamespace(name=name, arguments=args if isinstance(args, str) else json.dumps(args))

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


_ids = iter(range(10**9))


def _reply(content=None, calls=None):
    calls = [_ToolCall(next(_ids), n, a) for n, a in (calls or [])] or None
    msg = types.SimpleNamespace(content=content, tool_calls=calls)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class FakeLLM:
    """brain(messages, kwargs) returns either a string (final answer) or a list of (tool, args)."""
    def __init__(self, brain):
        self.brain, self.requests = brain, []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        out = self.brain(kwargs["messages"], kwargs)
        if isinstance(out, Exception):
            raise out
        return _reply(content=out) if isinstance(out, str) else _reply(calls=out)


def tool_results(messages):
    """The tool results so far, as (tool name, parsed result)."""
    names = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            names[tc["id"]] = tc["function"]["name"]
    out = []
    for m in messages:
        if m.get("role") == "tool":
            body = m["content"].split(": ", 1)[1] if m["content"].startswith("Tool result") else m["content"]
            try:
                out.append((names.get(m["tool_call_id"]), json.loads(body)))
            except json.JSONDecodeError:
                out.append((names.get(m["tool_call_id"]), body))
    return out


def workflow_brain(messages, kwargs):
    """Behaves like a well-behaved model following Foreman's workflow."""
    if kwargs.get("response_format"):                        # the workflow's "turn text into lists" call
        text = messages[-1]["content"]
        return json.dumps({"steps": ["Press Feed Hold and stop the spindle", "Note the alarm code"],
                           "safety": ["Apply lockout/tagout (SOP-05)"],
                           "parts": re.findall(r"\b[A-Z]{2}-\d{1,4}[A-Z]?\b", text),
                           "sources": ["SOP-01", "SOP-03", "SOP-05", "SOP-06"]})
    question = next(m["content"] for m in messages if m["role"] == "user")
    done = tool_results(messages)
    names = [n for n, _ in done]
    machine = re.search(r"M-\d\d", question)
    if machine and "predict_failure_risk" not in names:
        return [("predict_failure_risk", {"machine_id": machine.group()})]
    risk = next((r for n, r in done if n == "predict_failure_risk"), {})
    if risk.get("alert") and names.count("get_sop") == 0:
        return [("get_sop", {"sop_id": risk["sop"]})]
    if risk.get("alert") and names.count("get_sop") == 1:
        return [("get_sop", {"sop_id": "SOP-05"})]
    if risk.get("alert"):
        parts = ", ".join(p["part_no"] for p in risk.get("sop_parts", []) if p["fits_this_machine"]) or "none needed"
        return (f"Risk {risk['risk']}: {risk['likely_failure_type']} [{risk['sop']}]. "
                f"Stop the spindle and note the alarm code [{risk['sop']}]. Apply lockout/tagout [SOP-05]. "
                f"Compatible parts: {parts}.")
    return f"No alert: risk {risk.get('risk')}. The machine looks normal."


@pytest.fixture
def fake_llm(monkeypatch):
    """Install a fake model; call it with a brain function. Returns the FakeLLM (to inspect requests)."""
    import foreman.agent as agent
    import foreman.workflow as workflow

    def install(brain=workflow_brain):
        fake = FakeLLM(brain)
        monkeypatch.setattr(agent, "client", fake)
        monkeypatch.setattr(workflow, "client", fake)
        return fake
    return install


def rows(sql, *args):
    with db.get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, args)]


@pytest.fixture
def sql():
    return rows
