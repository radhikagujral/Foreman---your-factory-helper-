"""Unit tests for Foreman's guardrails. They run on a temporary database, so your real data is untouched.

Run from the project root:  pytest -q
"""
import asyncio
import json
import sqlite3

import pytest

import foreman.mcp_server as S
import foreman.tools as T
import foreman.workorders as W


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"

    def get_conn():
        c = sqlite3.connect(db)
        c.row_factory = sqlite3.Row
        return c

    for module in (W, T, S):
        monkeypatch.setattr(module, "get_conn", get_conn)
    monkeypatch.setattr(W, "_predict_risk", lambda m: {"risk": 0.95, "alert": True})
    monkeypatch.setattr(S, "AUDIT_LOG", tmp_path / "audit.jsonl")

    with get_conn() as c:
        c.execute("CREATE TABLE machines (machine_id TEXT, model TEXT)")
        c.executemany("INSERT INTO machines VALUES (?, ?)", [("M-03", "VM-200"), ("M-09", "HM-500")])
        c.execute("CREATE TABLE spare_parts (part_no TEXT, name TEXT, compatible_models TEXT, qty_in_stock INT)")
        c.executemany("INSERT INTO spare_parts VALUES (?, ?, ?, ?)",
                      [("SB-7205", "Spindle bearing", "VM-200,VM-350", 4),
                       ("SB-7310", "Spindle bearing", "HM-500", 0)])
    return tmp_path


def draft(machine="M-03", safety=None):
    return W.draft_work_order(machine, "overstrain", "risk 0.95", ["Inspect spindle"], safety or ["Wear gloves"],
                              ["SB-7205"], ["SOP-04"])


# ---------- human in the loop ----------

def test_mcp_has_no_approve_or_reject_tool():
    names = [t.name for t in asyncio.run(S.mcp.list_tools())]
    assert "draft_work_order" in names
    assert not any("approve" in n or "reject" in n for n in names)


def test_new_work_order_is_pending():
    wo = draft()
    assert wo["status"] == "pending_approval"


def test_approve_requires_reviewer_name():
    wo = draft()
    assert "error" in W.approve_work_order(wo["work_order_id"], "  ")


def test_reject_requires_reason():
    wo = draft()
    assert "error" in W.reject_work_order(wo["work_order_id"], "Kinjal", "")


def test_cannot_review_twice():
    wo = draft()
    assert W.approve_work_order(wo["work_order_id"], "Kinjal")["status"] == "approved"
    assert "error" in W.reject_work_order(wo["work_order_id"], "Kinjal", "changed my mind")


# ---------- drafting rules ----------

def test_lockout_tagout_always_added():
    wo = W.get_work_order(draft(safety=["Wear gloves"])["work_order_id"])
    assert any("SOP-05" in s for s in wo["safety"])


def test_duplicate_pending_order_blocked():
    first, second = draft(), draft()
    assert second["work_order_id"] == first["work_order_id"]
    assert len(W.list_work_orders("pending_approval")) == 1


def test_priority_high_on_alert():
    assert draft()["priority"] == "High"


def test_priority_critical_on_safety_risk():
    wo = W.draft_work_order("M-03", "smoke from motor", "burning smell", ["Stop"], ["Evacuate"], safety_risk=True)
    assert wo["priority"] == "Critical"


# ---------- parts reservation ----------

def test_reserve_refused_before_approval():
    wo = draft()
    assert "error" in S._reserve_part(wo["work_order_id"], "SB-7205", 1)


def test_reserve_refused_for_wrong_machine():
    wo = draft()
    W.approve_work_order(wo["work_order_id"], "Kinjal")
    assert "error" in S._reserve_part(wo["work_order_id"], "SB-7310", 1)   # HM-500 part, VM-200 machine


def test_reserve_refused_beyond_stock():
    wo = draft()
    W.approve_work_order(wo["work_order_id"], "Kinjal")
    assert "error" in S._reserve_part(wo["work_order_id"], "SB-7205", 5)   # only 4 in stock


def test_reserve_ok_takes_stock():
    wo = draft()
    W.approve_work_order(wo["work_order_id"], "Kinjal")
    result = S._reserve_part(wo["work_order_id"], "SB-7205", 3)
    assert result["left_in_stock"] == 1


# ---------- audit log ----------

def test_every_mcp_call_is_audited(temp_db):
    asyncio.run(S.mcp.call_tool("list_work_orders", {"status": ""}))
    lines = (temp_db / "audit.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["tool"] == "list_work_orders"