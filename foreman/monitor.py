"""Monitor job: score every machine and start an alert workflow for each new alert.

  python -m foreman.monitor --once        # one scan
  python -m foreman.monitor --every 300   # scan every 5 minutes until Ctrl+C
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid OpenMP clash between PyTorch and XGBoost
import xgboost  # noqa: F401

import argparse
import time
from datetime import datetime, timedelta

from .tools import list_at_risk_machines
from .workflow import list_runs, start_alert
from .workorders import list_work_orders

COOLDOWN_HOURS = 8   # one shift: after a work order, don't raise another for the same machine this soon


def recently_handled(machine_id, reading_time, cooldown_hours=COOLDOWN_HOURS):
    """True if this machine already got a work order (pending, approved or rejected) that
    covers the current alert: either it was made within the cooldown, or no new sensor
    reading has arrived since it was made. Stops one fault from producing a work order
    on every scan."""
    orders = [w for w in list_work_orders() if w["machine_id"] == machine_id]
    if not orders:
        return False
    last = datetime.fromisoformat(max(w["created_at"] for w in orders))
    if datetime.now() - last < timedelta(hours=cooldown_hours):
        return True
    if reading_time and last >= datetime.fromisoformat(str(reading_time)):
        return True
    return False


def scan_once(verbose=True, cooldown_hours=COOLDOWN_HOURS):
    """Start a workflow for every alerting machine that has no open run
    and no work order already covering this alert."""
    busy = {r["machine_id"] for r in list_runs(open_only=True)}
    started = []
    for m in list_at_risk_machines(top_n=100):
        if not m.get("alert") or m["machine_id"] in busy:
            continue
        if recently_handled(m["machine_id"], m.get("reading_time"), cooldown_hours):
            if verbose:
                print(f"{m['machine_id']}: alert already covered by a recent work order, skipping.")
            continue
        if verbose:
            print(f"Alert on {m['machine_id']} (risk {m.get('risk')}): starting workflow...", flush=True)
        result = start_alert(m["machine_id"])
        started.append(result)
        if verbose:
            print(f"  -> {result}", flush=True)
    if verbose and not started:
        print("No new alerts.")
    return started


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--every", type=int, default=300, help="seconds between scans")
    p.add_argument("--cooldown-hours", type=float, default=COOLDOWN_HOURS)
    args = p.parse_args()
    if args.once:
        scan_once(cooldown_hours=args.cooldown_hours)
    else:
        while True:
            scan_once(cooldown_hours=args.cooldown_hours)
            time.sleep(args.every)