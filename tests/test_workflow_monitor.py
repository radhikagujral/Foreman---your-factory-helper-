"""Alert workflow (LangGraph), monitor and work orders, with a scripted model."""
import json
from datetime import datetime, timedelta

import pytest

import foreman.monitor as monitor
import foreman.simulate as simulate
import foreman.workflow as workflow
import foreman.workorders as W
from foreman.db import get_conn


# ---------- workflow ----------

def test_healthy_machine_is_dismissed_as_noise(plant, fake_llm):
    fake_llm()
    r = workflow.start_alert("M-01")
    assert r["status"] == "dismissed_noise" and r["work_order_id"] is None


def test_alert_pauses_for_approval_with_a_good_work_order(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-10")
    r = workflow.start_alert("M-10")
    assert r["status"] == "awaiting_approval"
    wo = W.get_work_order(r["work_order_id"])
    assert wo["status"] == "pending_approval" and wo["priority"] == "High"
    assert wo["sources"] == ["SOP-03", "SOP-05"]          # only what the diagnosis cites
    assert any("SOP-05" in s for s in wo["safety"])
    assert wo["parts"] == ["MB-3K"]


def test_approve_needs_a_name_then_works(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    bad = workflow.resume(t, "approve", "  ")
    assert bad["status"] == "awaiting_approval" and "reviewer name" in bad["error"]
    assert workflow.resume(t, "approve", "Kinjal")["status"] == "approved"


def test_resume_a_finished_or_unknown_run_is_an_error_not_a_crash(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    workflow.resume(t, "approve", "Kinjal")
    again = workflow.resume(t, "reject", "Kinjal", "changed my mind")
    assert "not waiting for approval" in again["error"]
    assert W.get_work_order(again["work_order_id"])["status"] == "approved"
    assert "not waiting for approval" in workflow.resume("alert-nope", "approve", "Kinjal")["error"]


def test_reject_needs_reason_and_saves_an_eval_case(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    assert "reason" in workflow.resume(t, "reject", "Kinjal", "")["error"]
    assert workflow.resume(t, "reject", "Kinjal", "It's the bearing, not power")["status"] == "rejected"
    case = json.loads(workflow.REJECTED_CASES.read_text().splitlines()[-1])
    assert case["rejection_reason"] == "It's the bearing, not power" and case["machine_id"] == "M-07"


def test_edit_then_approve_and_bad_edit(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    bad = workflow.resume(t, "edit", "Kinjal", "", {"priority": "Urgent!!"})
    assert bad["status"] == "awaiting_approval" and "priority" in bad["error"]
    ok = workflow.resume(t, "edit", "Kinjal", "", {"priority": "Critical", "steps": "Stop\nInspect"})
    wo = W.get_work_order(ok["work_order_id"])
    assert ok["status"] == "approved" and wo["priority"] == "Critical" and wo["steps"] == ["Stop", "Inspect"]


def test_unknown_action_keeps_waiting(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    assert workflow.resume(t, "delete", "Kinjal")["status"] == "awaiting_approval"


def test_model_server_down_means_manual_review(plant, fake_llm):
    fake_llm(lambda m, k: ConnectionError("Ollama is not running"))
    simulate.inject_fault("M-07")
    r = workflow.start_alert("M-07")
    assert r["status"] == "needs_manual_review" and "diagnosis failed twice" in r["error"]
    assert W.list_work_orders() == []


def test_crash_inside_a_step_is_recorded_not_raised(plant, fake_llm, monkeypatch):
    fake_llm()
    monkeypatch.setattr(workflow, "predict_failure_risk", lambda m: 1 / 0)
    r = workflow.start_alert("M-07")
    assert r["status"] == "needs_manual_review" and "ZeroDivisionError" in r["error"]
    assert workflow.list_runs()[0]["status"] == "needs_manual_review"


def test_bad_json_from_the_structuring_step_falls_back(plant, fake_llm):
    from conftest import workflow_brain

    def brain(messages, kwargs):
        return "this is not json" if kwargs.get("response_format") else workflow_brain(messages, kwargs)
    fake_llm(brain)
    simulate.inject_fault("M-07")
    wo = W.get_work_order(workflow.start_alert("M-07")["work_order_id"])
    assert wo["steps"] and any("SOP-05" in s for s in wo["safety"])


def test_run_ids_are_unique(plant, fake_llm):
    fake_llm()
    ids = {workflow.start_alert("M-01")["thread_id"] for _ in range(5)}
    assert len(ids) == 5


def test_run_survives_a_restart(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    t = workflow.start_alert("M-07")["thread_id"]
    workflow._graph = None                                  # like restarting the app
    assert workflow.resume(t, "approve", "Kinjal")["status"] == "approved"


def test_reset_runs(plant, fake_llm):
    fake_llm()
    workflow.start_alert("M-01")
    workflow.reset_runs()
    assert workflow.list_runs() == []


# ---------- monitor ----------

def test_monitor_starts_one_workflow_per_alert(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-02")
    simulate.inject_fault("M-10", "heat")
    started = monitor.scan_once(verbose=False)
    assert sorted(W.get_work_order(r["work_order_id"])["machine_id"] for r in started) == ["M-02", "M-10"]
    assert monitor.scan_once(verbose=False) == []           # pending: no duplicates


def test_monitor_quiet_plant(plant, fake_llm):
    fake_llm()
    assert monitor.scan_once(verbose=False) == []


def test_no_new_work_order_after_approval(plant, fake_llm):
    """The bug: approving left the alert on, so every scan drafted a new work order."""
    fake_llm()
    simulate.inject_fault("M-05")
    r = monitor.scan_once(verbose=False)[0]
    workflow.resume(r["thread_id"], "approve", "Kinjal")
    for _ in range(3):
        assert monitor.scan_once(verbose=False) == []
    assert len(W.list_work_orders()) == 1


def test_no_new_work_order_after_rejection_either(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-05")
    r = monitor.scan_once(verbose=False)[0]
    workflow.resume(r["thread_id"], "reject", "Kinjal", "false alarm")
    assert monitor.scan_once(verbose=False) == []


def test_new_problem_after_cooldown_starts_again(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-05")
    r = monitor.scan_once(verbose=False)[0]
    workflow.resume(r["thread_id"], "approve", "Kinjal")
    with get_conn() as conn:                                 # pretend the order was made 9 hours ago
        conn.execute("UPDATE work_orders SET created_at = ?",
                     ((datetime.now() - timedelta(hours=9)).isoformat(timespec="seconds"),))
    simulate.inject_fault("M-05")                            # and new readings arrived since
    assert len(monitor.scan_once(verbose=False)) == 1


def test_failed_run_is_not_retried_every_scan(plant, fake_llm):
    fake_llm(lambda m, k: ConnectionError("Ollama down"))
    simulate.inject_fault("M-07")
    assert monitor.scan_once(verbose=False)[0]["status"] == "needs_manual_review"
    fake_llm()                                               # Ollama is back
    assert monitor.scan_once(verbose=False) == []            # but wait before retrying
    with workflow._runs_conn() as c:
        c.execute("UPDATE alert_runs SET started_at = ?",
                  ((datetime.now() - timedelta(minutes=31)).isoformat(timespec="seconds"),))
    assert monitor.scan_once(verbose=False)[0]["status"] == "awaiting_approval"


def test_a_run_that_is_starting_counts_as_busy(plant, fake_llm, monkeypatch):
    fake_llm()
    simulate.inject_fault("M-07")
    with workflow._runs_conn() as c:
        workflow.get_graph()
        c.execute("INSERT INTO alert_runs (thread_id, machine_id, started_at, status) VALUES ('x', 'M-07', ?, 'starting')",
                  (datetime.now().isoformat(timespec="seconds"),))
    assert monitor.scan_once(verbose=False) == []


def test_chat_drafted_order_also_blocks_the_monitor(plant, fake_llm):
    fake_llm()
    simulate.inject_fault("M-07")
    W.draft_work_order("M-07", "power failure", "risk 1.0", ["Stop"], ["Lockout"])
    assert monitor.scan_once(verbose=False) == []


# ---------- work orders ----------

def test_work_orders_table_is_created_and_old_empty_layout_replaced(plant):
    with get_conn() as conn:
        conn.execute("CREATE TABLE work_orders (id INTEGER PRIMARY KEY, machine_id TEXT, details_json TEXT)")
    assert W.list_work_orders() == []
    assert W.draft_work_order("M-01", "x", "y", ["a"], ["b"])["status"] == "pending_approval"


def test_old_layout_with_rows_is_never_deleted(plant):
    with get_conn() as conn:
        conn.execute("CREATE TABLE work_orders (id INTEGER PRIMARY KEY, machine_id TEXT, details_json TEXT)")
        conn.execute("INSERT INTO work_orders (machine_id) VALUES ('M-01')")
    with pytest.raises(RuntimeError, match="back it up"):
        W.list_work_orders()


def test_draft_input_cleanup(plant):
    r = W.draft_work_order("M-07", "power", "risk", "1. Stop\n- Inspect\n\n", "", ["sb-7205", " "], None)
    wo = W.get_work_order(r["work_order_id"])
    assert wo["steps"] == ["1. Stop", "Inspect"] and wo["parts"] == ["SB-7205"]
    assert any("SOP-05" in s for s in wo["safety"])


def test_draft_unknown_machine_and_unknown_part(plant):
    assert "error" in W.draft_work_order("M-99", "x", "y", ["a"], ["b"])
    r = W.draft_work_order("M-01", "x", "y", ["a"], ["b"], ["QQ-1"])
    assert "QQ-1" in r["warning"]


def test_edit_rules(plant):
    wo = W.draft_work_order("M-01", "x", "y", ["a"], ["b"])["work_order_id"]
    assert "error" in W.edit_work_order(wo, priority="Whenever")
    assert W.edit_work_order(wo, priority="Low")["priority"] == "Low"
    W.approve_work_order(wo, "Kinjal")
    assert "error" in W.edit_work_order(wo, steps=["new"])       # approved orders are final
    assert "error" in W.edit_work_order(999, steps=["x"])


def test_priority_rules_from_sop07(plant):
    simulate.inject_fault("M-09")
    assert W.draft_work_order("M-09", "x", "y", ["a"], ["b"])["priority"] == "High"            # alert
    assert W.draft_work_order("M-01", "x", "y", ["a"], ["b"], ["SB-7310"])["priority"] == "High"  # out of stock
    W.approve_work_order(W.list_work_orders("pending_approval")[0]["id"], "K")
    r = W.draft_work_order("M-02", "smoke", "burning smell", ["Stop"], ["Evacuate"], safety_risk=True)
    assert r["priority"] == "Critical"
    assert W.draft_work_order("M-03", "x", "y", ["a"], ["b"])["priority"] == "Medium"         # nothing urgent
