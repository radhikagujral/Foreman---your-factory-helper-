"""Foreman dashboard: plant status, alert workflows, chat with the agent, and work order approval.

Run from the project root:  ./run_dashboard.sh
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid OpenMP clash between PyTorch and XGBoost
import xgboost  # noqa: F401  load XGBoost's OpenMP before PyTorch's

import json

import pandas as pd
import streamlit as st

from foreman.agent import run_agent
from foreman.db import get_conn
from foreman.monitor import scan_once
from foreman.config import MODELS
from foreman.simulate import FAULTS, inject_fault, reset_factory
from foreman.tools import SENSORS, get_machine_info, list_at_risk_machines
from foreman.workflow import list_runs, resume, run_for_work_order
from foreman.workorders import (LEVELS, approve_work_order, edit_work_order,
                                list_work_orders, reject_work_order)

st.set_page_config(page_title="Foreman", layout="wide")


def setup_problem():
    """What's missing before the dashboard can run, in plain words (or None if all is fine)."""
    if not (MODELS / "failure_model.joblib").exists():
        return "No trained model yet. Run `python -m foreman.model` in the project folder, then refresh."
    try:
        with get_conn() as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except Exception as e:
        return f"Can't open the database: {e}"
    missing = {"machines", "sensor_readings", "spare_parts"} - tables
    if missing:
        return "The demo plant isn't set up yet. Run `python -m foreman.simulate` in the project folder, then refresh."
    return None


problem = setup_problem()
if problem:
    st.error(problem)
    st.stop()


# ---------- data helpers (cached so the page stays fast) ----------

@st.cache_data(ttl=60, show_spinner="Scoring all machines...")
def plant_status():
    rows = list_at_risk_machines(top_n=100)          # every machine, highest risk first
    return pd.DataFrame([{
        "machine": r.get("machine_id"),
        "model": r.get("model"),
        "risk": round(float(r.get("risk", 0)), 3),
        "alert": bool(r.get("alert")),
        "likely failure": r.get("likely_failure_type") if r.get("alert") else "",
        "SOP": r.get("sop") if r.get("alert") else "",
        "latest reading": r.get("reading_time"),
    } for r in rows])


@st.cache_data(ttl=60)
def sensor_history(machine_id, n=144):               # 144 readings = 24 hours
    with get_conn() as conn:
        df = pd.read_sql(f"SELECT ts, {', '.join(SENSORS)} FROM sensor_readings "
                         "WHERE machine_id = ? ORDER BY ts DESC LIMIT ?",
                         conn, params=(machine_id, n))
    return df.iloc[::-1].set_index("ts")


def show_trace(trace):
    """The agent's tool calls, so a user can see how it reached its answer."""
    with st.expander(f"How Foreman got this answer ({len(trace)} tool calls)"):
        for t in trace:
            st.markdown(f"**Step {t['step']}:** `{t['tool']}({t['args']})`")
            st.json(json.loads(json.dumps(t["result"], default=str)), expanded=False)


def review(wo_id, action, reviewer, note, edits=None):
    """Approve, reject or edit. If an alert workflow is waiting on this order, resume it;
    otherwise (the order came from the chat) update the order directly."""
    if not (reviewer or "").strip():
        st.error("Type your name in **Supervisor name** in the sidebar first.")
        return
    if action == "reject" and not (note or "").strip():
        st.error("Write a reason in the note box to reject (SOP-07).")
        return
    run = run_for_work_order(wo_id)
    if run and run["status"] == "awaiting_approval":
        result = resume(run["thread_id"], action, reviewer, note, edits)
        ok = result["status"] in ("approved", "rejected")
        message = f"Work order #{wo_id} {result['status']}" if ok else result.get("error")
    else:
        if action == "edit":
            edited = edit_work_order(wo_id, **(edits or {}))
            if "error" in edited:
                st.error(edited["error"])
                return
            action = "approve"
        result = (approve_work_order if action == "approve" else reject_work_order)(wo_id, reviewer, note)
        ok = "error" not in result
        message = f"Work order #{wo_id} {result['status']}" if ok else result["error"]
    if ok:
        st.toast(message)
        st.cache_data.clear()
        st.rerun()
    else:
        st.error(message)


# ---------- sidebar ----------

with st.sidebar:
    st.title("Foreman")
    st.caption("Maintenance copilot for a CNC machine shop. Demo data.")
    reviewer = st.text_input("Supervisor name", placeholder="Needed to approve or reject")
    st.divider()
    st.subheader("Monitor")
    if st.button("Run monitor now"):
        with st.spinner("Scanning machines and diagnosing new alerts (a few minutes per alert)..."):
            try:
                started = scan_once(verbose=False)
            except Exception as e:
                started = None
                st.error(f"Monitor failed: {e}")
        st.cache_data.clear()
        if started is not None:
            failed = [r for r in started if r.get("status") == "needs_manual_review"]
            st.success(f"Started {len(started)} alert workflow(s)" if started else "No new alerts")
            if failed:
                st.warning(f"{len(failed)} could not be diagnosed (is Ollama running?). See Alert workflows.")
    st.divider()
    st.subheader("Demo mode: simulate a fault")
    demo_machine = st.selectbox("Machine", [f"M-{i:02d}" for i in range(1, 13)], index=6)
    demo_kind = st.selectbox("Fault type", list(FAULTS), format_func=lambda k: k.replace("_", " "))
    if st.button("Inject fault"):
        inject_fault(demo_machine, demo_kind)
        st.cache_data.clear()
        st.success(f"{demo_kind.replace('_', ' ').capitalize()} fault injected into {demo_machine}")
    if st.button("Reset factory"):
        reset_factory()                  # fresh plant, no work orders, no workflow runs
        st.session_state.messages = []
        st.cache_data.clear()
        st.rerun()
    if st.button("Refresh data"):
        st.cache_data.clear()

pending = list_work_orders("pending_approval")
status_tab, chat_tab, wo_tab = st.tabs(
    ["Plant status", "Ask Foreman", f"Work orders ({len(pending)} pending)"])


# ---------- tab 1: plant status and alert workflows ----------

with status_tab:
    df = plant_status()
    runs = list_runs()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines", len(df))
    c2.metric("Failure alerts", int(df["alert"].sum()) if len(df) else 0)
    c3.metric("Awaiting approval", len(pending))
    c4.metric("Needs manual review", sum(r["status"] == "needs_manual_review" for r in runs))

    st.dataframe(df, hide_index=True, column_config={
        "risk": st.column_config.ProgressColumn("risk", min_value=0.0, max_value=1.0, format="%.2f"),
        "alert": st.column_config.CheckboxColumn("alert"),
    })

    st.subheader("Alert workflows")
    if runs:
        st.dataframe(pd.DataFrame(runs)[["machine_id", "started_at", "status", "work_order_id", "error"]],
                     hide_index=True)
    else:
        st.caption("No alert workflows yet. Click Run monitor now in the sidebar.")

    if len(df):
        machine = st.selectbox("Machine details", df["machine"], index=0)
        row = df[df["machine"] == machine].iloc[0]
        left, right = st.columns([1, 2])
        with left:
            if row["alert"]:
                st.error(f"Alert: risk {row['risk']:.2f}, likely {row['likely failure']} ({row['SOP']})")
            else:
                st.success(f"No alert: risk {row['risk']:.2f}")
            st.json(get_machine_info(machine))
        with right:
            sensor = st.selectbox("Sensor", SENSORS, index=SENSORS.index("torque_nm"))
            st.line_chart(sensor_history(machine)[sensor])
            st.caption("Last 24 hours, one reading every 10 minutes.")


# ---------- tab 2: chat with the agent ----------

with chat_tab:
    st.caption("Ask about a machine. Foreman checks the model, the SOPs and the stores, "
               "and can draft a work order. Runs on a local model, so answers take a minute or two.")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                show_trace(m["trace"])

    question = st.chat_input("e.g. What is the failure risk for M-07 and what should we do?")
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages][-6:]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Foreman is checking the plant..."):
            try:
                out = run_agent(question, history=history, verbose=False)
            except Exception as e:
                out = {"answer": f"Sorry, I couldn't reach the language model ({type(e).__name__}). "
                                 "Check that Ollama is running (`ollama serve`) and try again.", "trace": []}
        st.session_state.messages.append(
            {"role": "assistant", "content": out["answer"] or "", "trace": out["trace"]})
        st.cache_data.clear()
        st.rerun()


# ---------- tab 3: work orders (human in the loop) ----------

with wo_tab:
    st.caption("Foreman can only draft work orders. A supervisor approves, edits or rejects them here (SOP-07).")
    if not pending:
        st.info("No work orders waiting for approval.")

    for wo in pending:
        run = run_for_work_order(wo["id"])
        with st.container(border=True):
            st.markdown(f"#### #{wo['id']}  {wo['title']}")
            origin = "alert workflow" if run else "chat"
            st.markdown(f"**Priority: {wo['priority']}** · from the {origin} · drafted at {wo['created_at']}")
            for reason in wo["priority_reasons"]:
                st.caption(reason)
            st.markdown(f"**Evidence:** {wo['evidence']}")
            steps_col, safety_col = st.columns(2)
            steps_col.markdown("**Steps**\n\n" + "\n".join(f"1. {s}" for s in wo["steps"]))
            safety_col.markdown("**Safety**\n\n" + "\n".join(f"- {s}" for s in wo["safety"]))
            st.markdown(f"**Parts:** {', '.join(wo['parts']) or 'none'} · "
                        f"**Sources:** {', '.join(wo['sources']) or 'none'}")

            with st.expander("Edit before approving"):
                new_steps = st.text_area("Steps, one per line", "\n".join(wo["steps"]), key=f"steps_{wo['id']}")
                new_priority = st.selectbox("Priority", LEVELS, index=LEVELS.index(wo["priority"]),
                                            key=f"prio_{wo['id']}")
                if st.button("Save edits and approve", key=f"edit_{wo['id']}"):
                    review(wo["id"], "edit", reviewer, "edited by supervisor",
                           {"steps": new_steps, "priority": new_priority})

            note = st.text_input("Note (required to reject)", key=f"note_{wo['id']}")
            approve_col, reject_col, _ = st.columns([1, 1, 4])
            if approve_col.button("Approve", key=f"approve_{wo['id']}", type="primary"):
                review(wo["id"], "approve", reviewer, note)
            if reject_col.button("Reject", key=f"reject_{wo['id']}"):
                review(wo["id"], "reject", reviewer, note)

    st.subheader("History")
    done = [w for w in list_work_orders() if w["status"] != "pending_approval"]
    if done:
        st.dataframe(pd.DataFrame(done)[["id", "machine_id", "priority", "status",
                                         "reviewed_by", "reviewed_at", "review_note"]], hide_index=True)
    else:
        st.caption("No reviewed work orders yet.")
