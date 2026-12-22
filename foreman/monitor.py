"""Monitor job: score every machine and start an alert workflow for each new alert.

  python -m foreman.monitor --once        # one scan
  python -m foreman.monitor --every 300   # scan every 5 minutes until Ctrl+C
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid OpenMP clash between PyTorch and XGBoost
import xgboost  # noqa: F401

import argparse
import time

from .tools import list_at_risk_machines
from .workflow import list_runs, start_alert


def scan_once(verbose=True):
    """Start a workflow for every alerting machine that has no open run yet."""
    busy = {r["machine_id"] for r in list_runs(open_only=True)}
    started = []
    for m in list_at_risk_machines(top_n=100):
        if not m.get("alert") or m["machine_id"] in busy:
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
    args = p.parse_args()
    if args.once:
        scan_once()
    else:
        while True:
            scan_once()
            time.sleep(args.every)