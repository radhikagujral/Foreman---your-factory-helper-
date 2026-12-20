import pandas as pd
from .config import DATA
from .db import get_conn

COLS = ["udi", "product_id", "quality", "air_temp_k", "process_temp_k", "rpm",
        "torque_nm", "tool_wear_min", "failure", "twf", "hdf", "pwf", "osf", "rnf"]
MACHINES = [f"M-{i:02d}" for i in range(1, 13)]
MODEL_OF = {m: ("VM-200" if i < 4 else "VM-350" if i < 8 else "HM-500")
            for i, m in enumerate(MACHINES)}
# demo
def inject_fault(machine_id="M-07"):
    """Append a few readings showing overstrain: rising torque, high tool wear, falling rpm."""
    with get_conn() as conn:
        last = pd.read_sql("SELECT * FROM sensor_readings WHERE machine_id = ? ORDER BY ts DESC LIMIT 1",
                           conn, params=(machine_id,))
        rows = []
        for i in range(1, 7):
            r = last.iloc[0].to_dict()
            r.update(ts=str(pd.Timestamp(r["ts"]) + pd.Timedelta(minutes=10 * i)),
                     torque_nm=80 + 2 * i, rpm=1350 - 10 * i, tool_wear_min=200 + 3 * i,
                     failure=0, twf=0, hdf=0, pwf=0, osf=0, rnf=0)
            rows.append(r)
        pd.DataFrame(rows).to_sql("sensor_readings", conn, if_exists="append", index=False)
# demo end 
def main():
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
        conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_readings ON sensor_readings(machine_id, ts);
        CREATE TABLE IF NOT EXISTS work_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT, created_at TEXT,
            likely_cause TEXT, priority TEXT, details_json TEXT,
            status TEXT DEFAULT 'pending_approval', reviewed_by TEXT);
        CREATE TABLE IF NOT EXISTS ingest_log (
            doc_id TEXT PRIMARY KEY, file TEXT, sha256 TEXT,
            n_chunks INTEGER, ingested_at TEXT);
        """)

if __name__ == "__main__":
    main()