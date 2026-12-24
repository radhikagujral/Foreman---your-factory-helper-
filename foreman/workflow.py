"""Alert workflow as a LangGraph graph, with a pause for supervisor approval.

    triage -> diagnose -> draft -> await_approval -> finalize
       |         |          |            ^              |
      noise    failed     failed         +--- error ----+
       v         v          v
      END   needs review needs review

The graph's progress is saved in data/workflows.db, so a run can wait for
approval for hours (even across restarts) and then carry on.
"""
import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agent import client, run_agent
from .config import DATA, LLM_MODEL
from .db import _ClosingConnection
from .tools import predict_failure_risk
from .workorders import (approve_work_order, draft_work_order, edit_work_order,
                         get_work_order, reject_work_order)

WORKFLOW_DB = Path(DATA) / "workflows.db"
REJECTED_CASES = Path(DATA).parent / "evals" / "rejected_cases.jsonl"
FINAL = {"approved", "rejected", "dismissed_noise", "needs_manual_review"}


# ---------- the shared state every step reads and updates ----------

class AlertState(TypedDict, total=False):
    machine_id: str
    risk: float
    likely_failure_type: str
    sop: str
    unusual_readings: object
    diagnosis: str           # the agent's written diagnosis
    tool_calls: list         # the agent's trace
    work_order_id: int
    review: dict             # the supervisor's decision
    status: str
    error: str


# ---------- steps (nodes) ----------

def triage(state: AlertState):
    """Re-check the machine. If the alert has gone away, it was noise."""
    r = predict_failure_risk(state["machine_id"])
    if not isinstance(r, dict) or "error" in r:
        return {"status": "needs_manual_review", "error": f"risk check failed: {r}"}
    update = {"risk": r.get("risk"), "likely_failure_type": r.get("likely_failure_type"),
              "sop": r.get("sop"), "unusual_readings": r.get("unusual_readings")}
    update["status"] = "diagnosing" if r.get("alert") else "dismissed_noise"
    return update


def diagnose(state: AlertState):
    """Run the agent to investigate. Try twice, then hand over to a person."""
    question = (f"{state['machine_id']} has a failure-risk alert (risk {state.get('risk')}). "
                "Diagnose it: likely cause, procedure steps, compatible parts and lockout/tagout steps. "
                "Do not draft a work order; the workflow does that.")
    last_error = ""
    for _ in range(2):
        try:
            out = run_agent(question, verbose=False, exclude_tools=("draft_work_order",))
            if out.get("answer"):
                return {"diagnosis": out["answer"], "tool_calls": out["trace"], "status": "drafting"}
            last_error = "agent gave no answer"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
    return {"status": "needs_manual_review", "error": f"diagnosis failed twice: {last_error}"}


def _structure(diagnosis: str) -> dict:
    """Turn the agent's free text into lists for the work order (structured output)."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content":
                       "Extract from the maintenance diagnosis a JSON object with keys "
                       "steps, safety, parts, sources. Each is a list of short strings. "
                       "parts = part numbers that fit the machine (e.g. SB-7205), or []. "
                       "sources = document ids cited (e.g. SOP-03). Use only what the text says."},
                      {"role": "user", "content": diagnosis}])
        data = json.loads(resp.choices[0].message.content)
        return {k: data.get(k) or [] for k in ("steps", "safety", "parts", "sources")}
    except Exception:
        return {"steps": [diagnosis], "safety": [], "parts": [], "sources": []}


def draft(state: AlertState):
    """Save the diagnosis as a work order, pending approval."""
    s = _structure(state["diagnosis"])
    # Sources = only the documents the diagnosis actually cites, not everything the agent searched.
    cited = sorted(set(re.findall(r"\b(?:SOP-\d+|MAN-[A-Z0-9-]+|SAF-[A-Z-]+)\b", state["diagnosis"])))
    s["sources"] = cited or s["sources"]
    evidence = f"Model risk {state.get('risk')}; unusual readings: {state.get('unusual_readings')}"
    result = draft_work_order(
        machine_id=state["machine_id"],
        likely_cause=state.get("likely_failure_type") or "unknown",
        evidence=evidence, steps=s["steps"], safety=s["safety"],
        parts=s["parts"], sources=s["sources"])
    if "error" in result:
        return {"status": "needs_manual_review", "error": result["error"]}
    return {"work_order_id": result["work_order_id"], "status": "awaiting_approval", "error": ""}


def await_approval(state: AlertState):
    """Pause here until a supervisor decides. The run is saved and can wait for hours."""
    decision = interrupt({"work_order_id": state["work_order_id"],
                          "message": "Waiting for supervisor approval",
                          "last_error": state.get("error", "")})
    return {"review": decision}


def finalize(state: AlertState):
    """Apply the supervisor's decision to the work order."""
    rv = state.get("review") or {}
    wo, who, note = state["work_order_id"], rv.get("reviewer", ""), rv.get("note", "")
    action = rv.get("action")
    if action == "edit":
        edited = edit_work_order(wo, **(rv.get("edits") or {}))
        if "error" in edited:
            return {"error": edited["error"]}
        action = "approve"
    if action == "approve":
        result = approve_work_order(wo, who, note)
    elif action == "reject":
        result = reject_work_order(wo, who, note)
    else:
        result = {"error": f"unknown action {action!r}"}
    if "error" in result:
        return {"error": result["error"]}          # goes back to waiting
    if result["status"] == "rejected":
        _save_rejected_case(state, note)
    return {"status": result["status"], "error": ""}


def _save_rejected_case(state, reason):
    """Rejections become new eval cases: what the agent said and why a person disagreed."""
    REJECTED_CASES.parent.mkdir(parents=True, exist_ok=True)
    with open(REJECTED_CASES, "a") as f:
        f.write(json.dumps({"machine_id": state["machine_id"], "risk": state.get("risk"),
                            "likely_failure_type": state.get("likely_failure_type"),
                            "diagnosis": state.get("diagnosis"), "rejection_reason": reason,
                            "work_order": get_work_order(state["work_order_id"])}, default=str) + "\n")


# ---------- routing between steps ----------

def after_triage(state):
    return "diagnose" if state["status"] == "diagnosing" else END

def after_diagnose(state):
    return "draft" if state["status"] == "drafting" else END

def after_draft(state):
    return "await_approval" if state["status"] == "awaiting_approval" else END

def after_finalize(state):
    return "await_approval" if state.get("error") else END


# ---------- building the graph ----------

_graph = None

def get_graph():
    global _graph
    if _graph is None:
        g = StateGraph(AlertState)
        g.add_node("triage", triage)
        g.add_node("diagnose", diagnose)
        g.add_node("draft", draft)
        g.add_node("await_approval", await_approval)
        g.add_node("finalize", finalize)
        g.add_edge(START, "triage")
        g.add_conditional_edges("triage", after_triage, ["diagnose", END])
        g.add_conditional_edges("diagnose", after_diagnose, ["draft", END])
        g.add_conditional_edges("draft", after_draft, ["await_approval", END])
        g.add_edge("await_approval", "finalize")
        g.add_conditional_edges("finalize", after_finalize, ["await_approval", END])
        conn = sqlite3.connect(WORKFLOW_DB, check_same_thread=False, timeout=30)
        _graph = g.compile(checkpointer=SqliteSaver(conn))
        _ensure_runs_table()
    return _graph


# ---------- a small table listing every run, for the dashboard and the monitor ----------

def _runs_conn():
    c = sqlite3.connect(WORKFLOW_DB, timeout=30, factory=_ClosingConnection)   # closes after `with`
    c.row_factory = sqlite3.Row
    return c

def _ensure_runs_table():
    with _runs_conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS alert_runs (thread_id TEXT PRIMARY KEY, machine_id TEXT, "
                  "started_at TEXT, status TEXT, work_order_id INTEGER, error TEXT)")

def _record(thread_id, machine_id=None):
    values = get_graph().get_state({"configurable": {"thread_id": thread_id}}).values
    with _runs_conn() as c:
        c.execute("INSERT INTO alert_runs (thread_id, machine_id, started_at) VALUES (?,?,?) "
                  "ON CONFLICT(thread_id) DO NOTHING",
                  (thread_id, machine_id or values.get("machine_id"), datetime.now().isoformat(timespec="seconds")))
        c.execute("UPDATE alert_runs SET status = ?, work_order_id = ?, error = ? WHERE thread_id = ?",
                  (values.get("status"), values.get("work_order_id"), values.get("error"), thread_id))
    return {"thread_id": thread_id, **{k: values.get(k) for k in ("status", "work_order_id", "error")}}


# ---------- what the monitor and the dashboard call ----------

def start_alert(machine_id):
    """Start a run for one alert. Returns when it finishes or pauses for approval.
    The run is listed (status 'starting') before it begins, so a second scan doesn't start a duplicate,
    and an unexpected crash marks it 'needs_manual_review' instead of losing it."""
    get_graph()
    thread_id = f"alert-{machine_id}-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    with _runs_conn() as c:
        c.execute("INSERT INTO alert_runs (thread_id, machine_id, started_at, status) VALUES (?,?,?,?)",
                  (thread_id, machine_id, datetime.now().isoformat(timespec="seconds"), "starting"))
    try:
        get_graph().invoke({"machine_id": machine_id, "status": "new"}, {"configurable": {"thread_id": thread_id}})
    except Exception as e:
        with _runs_conn() as c:
            c.execute("UPDATE alert_runs SET status = 'needs_manual_review', error = ? WHERE thread_id = ?",
                      (f"{type(e).__name__}: {e}", thread_id))
        return {"thread_id": thread_id, "status": "needs_manual_review", "work_order_id": None,
                "error": f"{type(e).__name__}: {e}"}
    return _record(thread_id, machine_id)


def resume(thread_id, action, reviewer, note="", edits=None):
    """Give the paused run the supervisor's decision: approve, reject or edit."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = get_graph().get_state(config)
    if "await_approval" not in (snapshot.next or ()):
        status = snapshot.values.get("status") if snapshot.values else None
        return {"thread_id": thread_id, "status": status, "work_order_id": (snapshot.values or {}).get("work_order_id"),
                "error": f"This run is not waiting for approval (status: {status or 'unknown run'})."}
    get_graph().invoke(Command(resume={"action": action, "reviewer": reviewer,
                                       "note": note, "edits": edits or {}}), config)
    return _record(thread_id)


def list_runs(open_only=False):
    get_graph()
    with _runs_conn() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM alert_runs ORDER BY started_at DESC")]
    return [r for r in rows if r["status"] not in FINAL] if open_only else rows


def run_for_work_order(work_order_id):
    get_graph()
    with _runs_conn() as c:
        r = c.execute("SELECT * FROM alert_runs WHERE work_order_id = ?", (work_order_id,)).fetchone()
    return dict(r) if r else None


def reset_runs():
    """Forget every workflow run (used by the dashboard's Reset factory button)."""
    get_graph()
    with _runs_conn() as c:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for t in ("alert_runs", "checkpoints", "writes"):
            if t in tables:
                c.execute(f"DELETE FROM {t}")
