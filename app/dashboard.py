"""Foreman dashboard: plant status, chat with the agent, and work order approval.

Run from the project root:  streamlit run app/dashboard.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid OpenMP clash between PyTorch and XGBoost
import xgboost  # noqa: F401  load XGBoost's OpenMP before PyTorch's

import json
import subprocess, sys


import pandas as pd
import streamlit as st

from foreman.agent import run_agent
from foreman.db import get_conn
from foreman.simulate import inject_fault
from foreman.tools import SENSORS, get_machine_info, list_at_risk_machines
from foreman.workorders import approve_work_order, list_work_orders, reject_work_order

st.set_page_config(page_title="Foreman", layout="wide")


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


def handle_review(result):
    if "error" in result:
        st.error(result["error"])
    else:
        st.toast(f"Work order #{result['id']} {result['status']}")
        st.cache_data.clear()
        st.rerun()


# ---------- sidebar ----------

with st.sidebar:
    st.title("Foreman")
    st.caption("Maintenance copilot for a CNC machine shop. Demo data.")
    reviewer = st.text_input("Supervisor name", placeholder="Needed to approve or reject")
    st.divider()
    st.subheader("Demo controls")
    demo_machine = st.selectbox("Inject a fault into", [f"M-{i:02d}" for i in range(1, 13)], index=6)
    if st.button("Inject fault"):
        inject_fault(demo_machine)
        st.cache_data.clear()
        st.success(f"Fault injected into {demo_machine}")
    if st.button("Refresh data"):
        st.cache_data.clear()
    if st.button("Reset factory"):
        subprocess.run([sys.executable, "-m", "foreman.simulate"], check=True)
        st.cache_data.clear()
        st.rerun()

pending = list_work_orders("pending_approval")
status_tab, chat_tab, wo_tab = st.tabs(
    ["Plant status", "Ask Foreman", f"Work orders ({len(pending)} pending)"])


# ---------- tab 1: plant status ----------

with status_tab:
    df = plant_status()
    c1, c2, c3 = st.columns(3)
    c1.metric("Machines", len(df))
    c2.metric("Failure alerts", int(df["alert"].sum()) if len(df) else 0)
    c3.metric("Work orders awaiting approval", len(pending))

    st.dataframe(df, hide_index=True, column_config={
        "risk": st.column_config.ProgressColumn("risk", min_value=0.0, max_value=1.0, format="%.2f"),
        "alert": st.column_config.CheckboxColumn("alert"),
    })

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
               "and drafts a work order when there is an alert. Runs on a local model, so answers take a minute or two.")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                show_trace(m["trace"])

    question = st.chat_input("e.g. What is the failure risk for M-07 and what should we do?")
    if question:
        # Last few turns only, as plain text, so the context stays small.
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages][-6:]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Foreman is checking the plant..."):
            out = run_agent(question, history=history, verbose=False)
        st.session_state.messages.append(
            {"role": "assistant", "content": out["answer"] or "", "trace": out["trace"]})
        st.cache_data.clear()      # the agent may have drafted a work order
        st.rerun()


# ---------- tab 3: work orders (human in the loop) ----------

with wo_tab:
    st.caption("The agent can only draft work orders. A supervisor approves or rejects them here (SOP-07).")
    if not pending:
        st.info("No work orders waiting for approval.")

    for wo in pending:
        with st.container(border=True):
            st.markdown(f"#### #{wo['id']}  {wo['title']}")
            st.markdown(f"**Priority: {wo['priority']}** · drafted by {wo['created_by']} at {wo['created_at']}")
            for reason in wo["priority_reasons"]:
                st.caption(reason)
            st.markdown(f"**Evidence:** {wo['evidence']}")
            steps_col, safety_col = st.columns(2)
            steps_col.markdown("**Steps**\n\n" + "\n".join(f"1. {s}" for s in wo["steps"]))
            safety_col.markdown("**Safety**\n\n" + "\n".join(f"- {s}" for s in wo["safety"]))
            st.markdown(f"**Parts:** {', '.join(wo['parts']) or 'none'} · "
                        f"**Sources:** {', '.join(wo['sources']) or 'none'}")
            note = st.text_input("Note (required to reject)", key=f"note_{wo['id']}")
            approve_col, reject_col, _ = st.columns([1, 1, 4])
            if approve_col.button("Approve", key=f"approve_{wo['id']}", type="primary"):
                handle_review(approve_work_order(wo["id"], reviewer, note))
            if reject_col.button("Reject", key=f"reject_{wo['id']}"):
                handle_review(reject_work_order(wo["id"], reviewer, note))

    st.subheader("History")
    done = [w for w in list_work_orders() if w["status"] != "pending_approval"]
    if done:
        st.dataframe(pd.DataFrame(done)[["id", "machine_id", "priority", "status",
                                         "reviewed_by", "reviewed_at", "review_note"]], hide_index=True)
    else:
        st.caption("No reviewed work orders yet.")