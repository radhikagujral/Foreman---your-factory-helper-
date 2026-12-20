import numpy as np
import pandas as pd
from .db import get_conn
from .model import predict_failure_risk as _predict_risk
from .retrieve import search
from .workorders import draft_work_order, list_work_orders

SENSORS = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]

# Fixed mapping from the model's failure label to the shop SOP.
# Deterministic facts live in code, not in the LLM.
FAILURE_SOP = {
    "tool wear failure": "SOP-01",
    "heat dissipation failure": "SOP-02",
    "power failure": "SOP-03",
    "overstrain failure": "SOP-04",
}


def get_machine_info(machine_id: str):
    with get_conn() as conn:
        r = conn.execute("SELECT * FROM machines WHERE machine_id = ?", (machine_id,)).fetchone()
    return dict(r) if r else {"error": f"Unknown machine {machine_id}"}


def _machine_model(machine_id: str):
    """Return the machine's model, e.g. 'VM-350', or None."""
    return get_machine_info(machine_id).get("model")


def get_sensor_history(machine_id: str, n_readings: int = 36):
    with get_conn() as conn:
        df = pd.read_sql(f"SELECT ts, {', '.join(SENSORS)} FROM sensor_readings "
                         "WHERE machine_id = ? ORDER BY ts DESC LIMIT ?", conn,
                         params=(machine_id, min(int(n_readings), 200)))
    if df.empty:
        return {"error": f"No readings for {machine_id}"}
    df = df.iloc[::-1]                                   # oldest first
    summary = {}
    for c in SENSORS:
        y = df[c].to_numpy(dtype=float)
        slope = float(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) > 1 else 0.0
        summary[c] = {"latest": y[-1], "mean": round(y.mean(), 2), "min": y.min(), "max": y.max(),
                      "trend_per_reading": round(slope, 3)}
    return {"machine_id": machine_id, "from": df["ts"].iloc[0], "to": df["ts"].iloc[-1],
            "n_readings": len(df), "summary": summary}


def predict_failure_risk(machine_id: str):
    """ML risk for the latest reading, plus the matching SOP id and the machine model."""
    result = _predict_risk(machine_id)
    if isinstance(result, dict) and "error" not in result:
        result["sop"] = FAILURE_SOP.get(result.get("likely_failure_type"))
        result["model"] = _machine_model(machine_id)
    return result


def search_manuals(query: str, doc_type: str = "any"):
    hits = search(query, equipment_type="cnc_milling",
                  doc_types=None if doc_type in ("any", "", None) else [doc_type])
    return [{"source": f"{h['title']}, {h['section']}, p.{h['page']}", "text": h["text"][:1500]}
            for h in hits]


def check_spare_parts(part: str, machine_id: str = "", model: str = ""):
    """Find parts by name or part number. If a machine or model is given,
    mark each part with fits_this_machine instead of hiding the ones that don't fit."""
    if machine_id and not model:
        model = _machine_model(machine_id) or ""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM spare_parts WHERE name LIKE ? OR part_no LIKE ?",
                            (f"%{part}%", f"%{part}%")).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if model:
            models = [m.strip() for m in str(d.get("compatible_models", "")).split(",")]
            d["fits_this_machine"] = model in models
        out.append(d)
    return out or {"result": f"No matching part found for '{part}'"}


def list_at_risk_machines(top_n: int = 5):
    with get_conn() as conn:
        ids = [r["machine_id"] for r in conn.execute("SELECT machine_id FROM machines")]
    risks = sorted((predict_failure_risk(m) for m in ids), key=lambda r: r.get("risk", 0), reverse=True)
    return risks[:top_n]


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


MID = {"machine_id": {"type": "string", "description": "Machine ID, e.g. M-07"}}
TOOL_SCHEMAS = [
    tool("get_machine_info", "Get a machine's type, model and location.", MID, ["machine_id"]),
    tool("get_sensor_history", "Summarise a machine's recent sensor readings (latest, mean, min, max, trend). "
         "One reading every 10 minutes.",
         {**MID, "n_readings": {"type": "integer", "description": "How many recent readings, default 36 (6 hours)"}},
         ["machine_id"]),
    tool("predict_failure_risk", "Run the ML model on a machine's latest reading: failure risk (0-1), "
         "whether it's an alert, likely failure type, unusual readings, the matching SOP id "
         "and the machine's model.", MID, ["machine_id"]),
    tool("search_manuals", "Search equipment manuals, SOPs and safety documents. Returns passages with sources. "
         "Use specific queries, e.g. 'SOP-04 overstrain torque overload procedure'.",
         {"query": {"type": "string"},
          "doc_type": {"type": "string", "enum": ["sop", "manual", "safety"],
                       "description": "Optional; leave it out to search everything. "
                                      "'sop' = the shop's own repair procedures (best for responding to a failure), "
                                      "'manual' = manufacturer manuals, 'safety' = OSHA guides."}},
         ["query"]),
    tool("check_spare_parts", "Check stock of a spare part by name or part number. "
         "Pass machine_id to see whether each part fits that machine (fits_this_machine).",
         {"part": {"type": "string", "description": "Part name or number, e.g. 'spindle bearing' or 'SB-7205'"},
          **MID},
         ["part"]),
    tool("list_at_risk_machines", "List the machines with the highest failure risk right now.",
         {"top_n": {"type": "integer"}}, []),
    tool("draft_work_order", "Draft a maintenance work order for a supervisor to approve. "
         "Priority is set automatically from SOP-07. The work order is NOT released until a person approves it.",
         {**MID,
          "likely_cause": {"type": "string", "description": "e.g. 'power failure: spindle overload'"},
          "evidence": {"type": "string", "description": "Risk score and unusual readings that support the cause"},
          "steps": {"type": "array", "items": {"type": "string"}, "description": "Inspection and repair steps from the SOP"},
          "safety": {"type": "array", "items": {"type": "string"}, "description": "Safety precautions, including lockout/tagout (SOP-05)"},
          "parts": {"type": "array", "items": {"type": "string"}, "description": "Part numbers needed that fit this machine, e.g. ['SB-7205']"},
          "sources": {"type": "array", "items": {"type": "string"}, "description": "Documents used, e.g. ['SOP-03', 'SOP-05']"},
          "safety_risk": {"type": "boolean", "description": "True only if people could be hurt (smoke, fire, electrical damage)"}},
         ["machine_id", "likely_cause", "evidence", "steps", "safety"]),
    tool("list_work_orders", "List work orders, optionally by status.",
         {"status": {"type": "string", "enum": ["pending_approval", "approved", "rejected"]}}, []),
]

FUNCTIONS = {"get_machine_info": get_machine_info, "get_sensor_history": get_sensor_history,
             "predict_failure_risk": predict_failure_risk, "search_manuals": search_manuals,
             "check_spare_parts": check_spare_parts, "list_at_risk_machines": list_at_risk_machines,
             "draft_work_order": draft_work_order, "list_work_orders": list_work_orders}