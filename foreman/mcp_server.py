"""Foreman MCP server: lets any MCP client (Claude Desktop, an IDE, another agent) use Foreman.

Guardrails live here, in the server, not in a prompt:
- there is no approve or reject tool: only a person releases work orders (dashboard or CLI)
- draft_work_order adds lockout/tagout, blocks duplicates and sets SOP-07 priority (workorders.py)
- reserve_part only works for an APPROVED work order, only for parts that fit, never beyond stock
- every tool call is written to an audit log (data/mcp_audit.jsonl)

Run (stdio, as MCP clients start it):  python -m foreman.mcp_server
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid OpenMP clash between PyTorch and XGBoost
import xgboost  # noqa: F401

import functools
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

try:                                            # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                             # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from . import tools as T
from . import workorders as W
from .config import DATA
from .db import get_conn

AUDIT_LOG = Path(DATA) / "mcp_audit.jsonl"

mcp = _Server("foreman", instructions=(
    "Foreman is a maintenance copilot for a CNC machine shop (machines M-01 to M-12). "
    "Use the tools for real data; never guess readings, risk or stock. "
    "You can draft work orders but cannot approve them: a supervisor does that in the Foreman dashboard."))


def _plain(obj):
    """Make results JSON-safe (numpy numbers become normal numbers)."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def audited(fn):
    """Run a tool, never crash the server, and write every call to the audit log."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = _plain(fn(*args, **kwargs))
            ok = not (isinstance(result, dict) and "error" in result)
        except Exception as e:
            result, ok = {"error": f"{type(e).__name__}: {e}"}, False
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG, "a") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "tool": fn.__name__,
                                "args": kwargs or list(args), "ok": ok,
                                "result": str(result)[:300]}, default=str) + "\n")
        return result
    return wrapper


# ---------- read-only tools ----------

@mcp.tool()
@audited
def get_machine_info(machine_id: str) -> dict:
    """A machine's type, model and line, e.g. machine_id 'M-07'."""
    return T.get_machine_info(machine_id)


@mcp.tool()
@audited
def get_sensor_history(machine_id: str, n_readings: int = 36) -> dict:
    """Summary of recent sensor readings (latest, mean, min, max, trend). One reading every 10 minutes."""
    return T.get_sensor_history(machine_id, n_readings)


@mcp.tool()
@audited
def predict_failure_risk(machine_id: str) -> dict:
    """ML failure risk (0-1) for a machine's latest reading, alert flag, likely failure type,
    matching SOP id and the machine model."""
    return T.predict_failure_risk(machine_id)


@mcp.tool()
@audited
def list_at_risk_machines(top_n: int = 5) -> list:
    """Machines ranked by current failure risk, highest first."""
    return T.list_at_risk_machines(top_n)


@mcp.tool()
@audited
def search_manuals(query: str, doc_type: str = "any") -> list:
    """Search the SOPs, manufacturer manuals and OSHA guides. doc_type: 'sop' (repair procedures),
    'manual', 'safety', or 'any'. Returns passages with their sources."""
    return T.search_manuals(query, doc_type)


@mcp.tool()
@audited
def get_sop(sop_id: str) -> dict:
    """Full text of one shop SOP by id, e.g. 'SOP-03' (power failure) or 'SOP-05' (lockout/tagout),
    with the part numbers it names."""
    return T.get_sop(sop_id)


@mcp.tool()
@audited
def check_spare_parts(part: str, machine_id: str = "") -> list | dict:
    """Stock of a spare part by name or part number. Pass machine_id to see fits_this_machine."""
    return T.check_spare_parts(part, machine_id)


@mcp.tool()
@audited
def list_work_orders(status: str = "") -> list:
    """Work orders, newest first. status: 'pending_approval', 'approved', 'rejected', or empty for all."""
    return W.list_work_orders(status or None)


@mcp.tool()
@audited
def get_work_order(work_order_id: int) -> dict:
    """One work order with its steps, safety, parts, priority and review details."""
    return W.get_work_order(work_order_id)


# ---------- tools that change things (each with server-side guardrails) ----------

@mcp.tool()
@audited
def draft_work_order(machine_id: str, likely_cause: str, evidence: str, steps: list[str],
                     safety: list[str], parts: Optional[list[str]] = None,
                     sources: Optional[list[str]] = None, safety_risk: bool = False) -> dict:
    """Draft a maintenance work order. It is saved as pending_approval and is NOT released until a
    supervisor approves it in the Foreman dashboard. Priority is set automatically from SOP-07."""
    return W.draft_work_order(machine_id, likely_cause, evidence, steps, safety,
                              parts or [], sources or [], safety_risk)


@mcp.tool()
@audited
def reserve_part(work_order_id: int, part_no: str, qty: int = 1) -> dict:
    """Reserve spare parts for an APPROVED work order. Refused if the order isn't approved,
    the part doesn't fit the machine, or there isn't enough stock."""
    return _reserve_part(work_order_id, part_no, qty)


def _reserve_part(work_order_id, part_no, qty):
    if int(qty) < 1:
        return {"error": "qty must be at least 1"}
    wo = W.get_work_order(work_order_id)
    if "error" in wo:
        return wo
    if wo["status"] != "approved":
        return {"error": f"Work order {work_order_id} is {wo['status']}: parts can only be reserved "
                         "for an approved work order."}
    part_no = part_no.strip().upper()
    model = T._machine_model(wo["machine_id"])
    with get_conn() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS part_reservations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                     "work_order_id INTEGER, part_no TEXT, qty INTEGER, reserved_at TEXT)")
        row = conn.execute("SELECT qty_in_stock, compatible_models FROM spare_parts WHERE part_no = ?",
                           (part_no,)).fetchone()
        if row is None:
            return {"error": f"Unknown part {part_no}"}
        fits = [m.strip() for m in str(row["compatible_models"]).split(",")]
        if model and model not in fits:
            return {"error": f"{part_no} fits {', '.join(fits)}, not {wo['machine_id']} ({model})."}
        # Only take stock if enough is left, in one step, so two requests can't over-reserve.
        cur = conn.execute("UPDATE spare_parts SET qty_in_stock = qty_in_stock - ? "
                           "WHERE part_no = ? AND qty_in_stock >= ?", (int(qty), part_no, int(qty)))
        if cur.rowcount == 0:
            return {"error": f"Only {row['qty_in_stock']} of {part_no} in stock; cannot reserve {qty}."}
        conn.execute("INSERT INTO part_reservations (work_order_id, part_no, qty, reserved_at) VALUES (?,?,?,?)",
                     (int(work_order_id), part_no, int(qty), datetime.now().isoformat(timespec="seconds")))
        left = conn.execute("SELECT qty_in_stock FROM spare_parts WHERE part_no = ?", (part_no,)).fetchone()[0]
    return {"reserved": int(qty), "part_no": part_no, "work_order_id": int(work_order_id), "left_in_stock": left}


# ---------- a resource: read-only context a client can attach ----------

@mcp.resource("foreman://machines/{machine_id}/history")
def machine_history(machine_id: str) -> str:
    """A machine's details and its full work order history."""
    orders = [w for w in W.list_work_orders() if w["machine_id"] == machine_id]
    return json.dumps(_plain({"machine": T.get_machine_info(machine_id), "work_orders": orders}), indent=2)


if __name__ == "__main__":
    mcp.run()          # stdio: the client starts this process and talks to it over stdin/stdout