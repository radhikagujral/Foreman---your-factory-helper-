"""Demo plant: loads the AI4I dataset as 12 machines, and can inject faults for demos.

  python -m foreman.simulate                 # rebuild the demo plant (keeps work orders)
  python -m foreman.simulate --reset         # clean slate: plant, work orders, reservations, workflows
  python -m foreman.simulate --fault M-07 power
"""
import argparse

import pandas as pd

from .config import DATA
from .db import get_conn

COLS = ["udi", "product_id", "quality", "air_temp_k", "process_temp_k", "rpm",
        "torque_nm", "tool_wear_min", "failure", "twf", "hdf", "pwf", "osf", "rnf"]
MACHINES = [f"M-{i:02d}" for i in range(1, 13)]
MODEL_OF = {m: ("VM-200" if i < 4 else "VM-350" if i < 8 else "HM-500")
            for i, m in enumerate(MACHINES)}

# The final reading of each fault type. Each was checked against the trained model:
# it raises an alert and the model names the matching failure type.
FAULTS = {
    "power": dict(torque_nm=92.0, rpm=1290.0, tool_wear_min=218.0),                       # power failure
    "overstrain": dict(torque_nm=60.0, rpm=1400.0, tool_wear_min=215.0, quality="L"),     # overstrain failure
    "heat": dict(air_temp_k=302.5, process_temp_k=310.5, rpm=1300.0, torque_nm=50.0,
                 tool_wear_min=100.0, quality="M"),                                       # heat dissipation failure
    "tool_wear": dict(torque_nm=35.0, rpm=1550.0, tool_wear_min=225.0, quality="H"),      # tool wear failure
}


def inject_fault(machine_id="M-07", kind="power"):
    """Demo only: append 6 readings (10 minutes apart) drifting from the machine's last reading
    to a fault pattern. kind: power, overstrain, heat or tool_wear."""
    if kind not in FAULTS:
        raise ValueError(f"Unknown fault kind {kind!r}; choose from {', '.join(FAULTS)}")
    with get_conn() as conn:
        last = pd.read_sql("SELECT * FROM sensor_readings WHERE machine_id = ? ORDER BY ts DESC LIMIT 1",
                           conn, params=(machine_id,))
        if last.empty:
            raise ValueError(f"Unknown machine {machine_id}")
        start, target = last.iloc[0].to_dict(), FAULTS[kind]
        rows = []
        for i in range(1, 7):
            r = dict(start)
            for col, end in target.items():
                if col == "quality":
                    r[col] = end
                else:
                    r[col] = round(float(start[col]) + (end - float(start[col])) * i / 6, 1)
            r.update(ts=str(pd.Timestamp(start["ts"]) + pd.Timedelta(minutes=10 * i)),
                     failure=0, twf=0, hdf=0, pwf=0, osf=0, rnf=0)
            rows.append(r)
        pd.DataFrame(rows).to_sql("sensor_readings", conn, if_exists="append", index=False)


def main():
    """Rebuild the demo plant: readings, machines and spare parts (stock back to full)."""
    df = pd.read_csv(DATA / "raw" / "ai4i2020.csv")
    df.columns = COLS
    df["machine_id"] = [MACHINES[i % 12] for i in range(len(df))]
    df["seq"] = df.groupby("machine_id").cumcount()
    last = df.groupby("machine_id")["seq"].transform("max")
    now = pd.Timestamp.now().floor("min")
    df["ts"] = (now - pd.to_timedelta((last - df["seq"]) * 10, unit="m")).astype(str)

    machines = pd.DataFrame([{
        "machine_id": m, "machine_type": "cnc_milling", "model": MODEL_OF[m],
        "location": f"Line {1 + i // 4}"} for i, m in enumerate(MACHINES)])

    parts = pd.DataFrame([
        {"part_no": "SB-7205", "name": "Spindle bearing", "compatible_models": "VM-200,VM-350", "qty_in_stock": 4},
        {"part_no": "SB-7310", "name": "Spindle bearing", "compatible_models": "HM-500", "qty_in_stock": 0},
        {"part_no": "TH-12", "name": "End mill tool holder", "compatible_models": "VM-200,VM-350,HM-500", "qty_in_stock": 10},
        {"part_no": "CF-90", "name": "Coolant filter", "compatible_models": "VM-200,VM-350,HM-500", "qty_in_stock": 6},
        {"part_no": "FN-40", "name": "Cooling fan", "compatible_models": "VM-200,VM-350,HM-500", "qty_in_stock": 3},
        {"part_no": "MB-3K", "name": "Spindle motor brushes", "compatible_models": "HM-500", "qty_in_stock": 2},
    ])

    with get_conn() as conn:
        df.drop(columns=["seq"]).to_sql("sensor_readings", conn, if_exists="replace", index=False)
        machines.to_sql("machines", conn, if_exists="replace", index=False)
        parts.to_sql("spare_parts", conn, if_exists="replace", index=False)
        # work_orders is created by workorders.py (one layout, in one place).
        conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_readings ON sensor_readings(machine_id, ts);
        CREATE TABLE IF NOT EXISTS ingest_log (
            doc_id TEXT PRIMARY KEY, file TEXT, sha256 TEXT,
            n_chunks INTEGER, ingested_at TEXT);
        """)


def reset_factory():
    """Clean slate for demos: fresh plant, no work orders or part reservations, no workflow runs.
    (Without clearing work orders, the monitor's cooldown would skip machines after a reset.)"""
    main()
    with get_conn() as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for t in ("work_orders", "part_reservations"):
            if t in tables:
                conn.execute(f"DELETE FROM {t}")
    from .workflow import reset_runs          # imported here so the simulator doesn't need LangGraph
    reset_runs()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reset", action="store_true", help="also clear work orders and workflow runs")
    p.add_argument("--fault", nargs=2, metavar=("MACHINE", "KIND"), help="inject a fault, e.g. M-07 power")
    args = p.parse_args()
    if args.fault:
        inject_fault(*args.fault)
    elif args.reset:
        reset_factory()
    else:
        main()
