"""Work orders: drafted by the Foreman agent, approved or rejected by a person (SOP-07).

The agent can only DRAFT. Approving and rejecting are deliberately not agent tools:
a human signs off every work order before it is released to maintenance.

CLI:
  python -m foreman.workorders list [pending_approval|approved|rejected]
  python -m foreman.workorders show 1
  python -m foreman.workorders approve 1 "Kinjal" ["optional note"]
  python -m foreman.workorders reject 1 "Kinjal" "reason (required)"
"""
import json
import sys
from datetime import datetime

from .db import get_conn
from .model import predict_failure_risk as _predict_risk

COLUMNS = {"id", "machine_id", "title", "likely_cause", "evidence", "steps", "safety", "parts",
           "sources", "priority", "priority_reasons", "status", "created_by", "created_at",
           "reviewed_by", "reviewed_at", "review_note"}

SCHEMA = """CREATE TABLE IF NOT EXISTS work_orders (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    machine_id       TEXT NOT NULL,
    title            TEXT NOT NULL,
    likely_cause     TEXT,
    evidence         TEXT,
    steps            TEXT,      -- JSON list
    safety           TEXT,      -- JSON list
    parts            TEXT,      -- JSON list of part numbers
    sources          TEXT,      -- JSON list
    priority         TEXT NOT NULL,
    priority_reasons TEXT,      -- JSON list
    status           TEXT NOT NULL DEFAULT 'pending_approval',
    created_by       TEXT NOT NULL DEFAULT 'foreman-agent',
    created_at       TEXT NOT NULL,
    reviewed_by      TEXT,
    reviewed_at      TEXT,
    review_note      TEXT
)"""

LIST_FIELDS = ("steps", "safety", "parts", "sources", "priority_reasons")
LEVELS = ["Low", "Medium", "High", "Critical"]


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _as_list(x):
    """Small models sometimes send a string where a list is expected."""
    if x is None:
        return []
    if isinstance(x, str):
        return [line.strip("-• ").strip() for line in x.splitlines() if line.strip()]
    return [str(i).strip() for i in x if str(i).strip()]


def ensure_table():
    """Create work_orders; replace an older empty layout from simulate.py if needed."""
    with get_conn() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(work_orders)")}
        if cols and cols != COLUMNS:
            if conn.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0]:
                raise RuntimeError("work_orders has an old layout and contains rows: back it up, then drop it.")
            conn.execute("DROP TABLE work_orders")
        conn.execute(SCHEMA)


def _out_of_stock(parts):
    """Return (out_of_stock, unknown) part numbers."""
    out, unknown = [], []
    with get_conn() as conn:
        for p in parts:
            row = conn.execute("SELECT qty_in_stock FROM spare_parts WHERE part_no = ?", (p,)).fetchone()
            if row is None:
                unknown.append(p)
            elif row["qty_in_stock"] <= 0:
                out.append(p)
    return out, unknown


def suggest_priority(machine_id, parts, safety_risk=False):
    """SOP-07 priority, computed in code from real data, not chosen by the LLM."""
    level, reasons = "Low", []

    def raise_to(new, why):
        nonlocal level
        if LEVELS.index(new) > LEVELS.index(level):
            level = new
        reasons.append(why)

    if safety_risk:
        raise_to("Critical", "Rule 1: people could be hurt")
    risk = _predict_risk(machine_id)
    if isinstance(risk, dict) and risk.get("alert"):
        raise_to("High", f"Rule 2: active failure-risk alert (risk {risk.get('risk')})")
    out, _ = _out_of_stock(parts)
    if out:
        raise_to("High", f"Rule 4: part out of stock ({', '.join(out)}); notify purchasing today")
    if not reasons:
        raise_to("Medium", "No active alert: schedule within 2 working days")
    return level, reasons


def draft_work_order(machine_id, likely_cause, evidence, steps, safety,
                     parts=None, sources=None, safety_risk=False):
    """Agent tool: create a work order with status pending_approval."""
    ensure_table()
    steps, safety, sources = _as_list(steps), _as_list(safety), _as_list(sources)
    parts = [p.upper() for p in _as_list(parts)]

    with get_conn() as conn:
        if not conn.execute("SELECT 1 FROM machines WHERE machine_id = ?", (machine_id,)).fetchone():
            return {"error": f"Unknown machine {machine_id}"}
        dup = conn.execute("SELECT id, priority FROM work_orders WHERE machine_id = ? "
                           "AND status = 'pending_approval'", (machine_id,)).fetchone()
    if dup:
        return {"work_order_id": dup["id"], "priority": dup["priority"], "status": "pending_approval",
                "message": "A pending work order already exists for this machine; no duplicate created."}

    # SOP-07 rule 5: every work order lists lockout/tagout.
    if not any("SOP-05" in s or "lockout" in s.lower() for s in safety):
        safety.append("Apply lockout/tagout per SOP-05 before any work inside the enclosure.")

    priority, reasons = suggest_priority(machine_id, parts, bool(safety_risk))
    _, unknown = _out_of_stock(parts)

    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO work_orders (machine_id, title, likely_cause, evidence, steps, safety, parts, "
            "sources, priority, priority_reasons, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (machine_id, f"{machine_id}: {likely_cause}"[:120], likely_cause, evidence,
             json.dumps(steps), json.dumps(safety), json.dumps(parts), json.dumps(sources),
             priority, json.dumps(reasons), _now()))
        wo_id = cur.lastrowid

    result = {"work_order_id": wo_id, "priority": priority, "priority_reasons": reasons,
              "status": "pending_approval",
              "message": "Drafted, not released: the shift supervisor must approve it (SOP-07)."}
    if unknown:
        result["warning"] = f"Unknown part numbers, check them: {', '.join(unknown)}"
    return result


def _row(r):
    d = dict(r)
    for f in LIST_FIELDS:
        d[f] = json.loads(d[f]) if d.get(f) else []
    return d


def get_work_order(wo_id):
    ensure_table()
    with get_conn() as conn:
        r = conn.execute("SELECT * FROM work_orders WHERE id = ?", (int(wo_id),)).fetchone()
    return _row(r) if r else {"error": f"No work order {wo_id}"}


def list_work_orders(status=None):
    ensure_table()
    sql, args = "SELECT * FROM work_orders", ()
    if status:
        sql, args = sql + " WHERE status = ?", (status,)
    with get_conn() as conn:
        rows = conn.execute(sql + " ORDER BY id DESC", args).fetchall()
    return [_row(r) for r in rows]


def edit_work_order(wo_id, steps=None, safety=None, parts=None, priority=None):
    """Human only: a supervisor changes a pending work order before approving it."""
    ensure_table()
    changes = {}
    if steps is not None:
        changes["steps"] = json.dumps(_as_list(steps))
    if safety is not None:
        changes["safety"] = json.dumps(_as_list(safety))
    if parts is not None:
        changes["parts"] = json.dumps([p.upper() for p in _as_list(parts)])
    if priority is not None:
        if priority not in LEVELS:
            return {"error": f"priority must be one of {LEVELS}"}
        changes["priority"] = priority
    with get_conn() as conn:
        r = conn.execute("SELECT status FROM work_orders WHERE id = ?", (int(wo_id),)).fetchone()
        if r is None:
            return {"error": f"No work order {wo_id}"}
        if r["status"] != "pending_approval":
            return {"error": f"Work order {wo_id} is already {r['status']}."}
        if changes:
            sets = ", ".join(f"{k} = ?" for k in changes)
            conn.execute(f"UPDATE work_orders SET {sets} WHERE id = ?", (*changes.values(), int(wo_id)))
    return get_work_order(wo_id)


def _review(wo_id, new_status, reviewer, note):
    ensure_table()
    if not str(reviewer).strip():
        return {"error": "A reviewer name is required."}
    with get_conn() as conn:
        r = conn.execute("SELECT status FROM work_orders WHERE id = ?", (int(wo_id),)).fetchone()
        if r is None:
            return {"error": f"No work order {wo_id}"}
        if r["status"] != "pending_approval":
            return {"error": f"Work order {wo_id} is already {r['status']}."}
        conn.execute("UPDATE work_orders SET status = ?, reviewed_by = ?, reviewed_at = ?, review_note = ? "
                     "WHERE id = ?", (new_status, reviewer, _now(), note, int(wo_id)))
    return get_work_order(wo_id)


def approve_work_order(wo_id, reviewer, note=""):
    """Human only: release a drafted work order to maintenance."""
    return _review(wo_id, "approved", reviewer, note)


def reject_work_order(wo_id, reviewer, reason):
    """Human only: reject with a reason (SOP-07 requires one)."""
    if not str(reason).strip():
        return {"error": "A rejection reason is required (SOP-07)."}
    return _review(wo_id, "rejected", reviewer, reason)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["list"]
    if cmd == "list":
        out = list_work_orders(args[0] if args else None)
    elif cmd == "show":
        out = get_work_order(args[0])
    elif cmd == "approve":
        out = approve_work_order(args[0], args[1], args[2] if len(args) > 2 else "")
    elif cmd == "reject":
        out = reject_work_order(args[0], args[1], args[2] if len(args) > 2 else "")
    else:
        out = {"error": f"unknown command {cmd}"}
    print(json.dumps(out, indent=2, default=str))