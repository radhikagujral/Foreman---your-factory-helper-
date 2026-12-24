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
from .workflow import FINAL, list_runs, start_alert
from .workorders import list_work_orders

COOLDOWN_HOURS = 8   # one shift: after a work order, don't raise another for the same machine this soon
RETRY_MINUTES = 30   # after a failed run (e.g. Ollama was down), wait this long before trying that machine again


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


def recently_failed(machine_id, runs, retry_minutes=RETRY_MINUTES):
    """True if a run for this machine failed recently, so a broken setup doesn't retry every scan."""
    for r in runs:
        if r["machine_id"] == machine_id and r["status"] == "needs_manual_review" and r.get("started_at"):
            if datetime.now() - datetime.fromisoformat(r["started_at"]) < timedelta(minutes=retry_minutes):
                return True
    return False


def scan_once(verbose=True, cooldown_hours=COOLDOWN_HOURS):
    """Start a workflow for every alerting machine that has no open run,
    no recent failed run and no work order already covering this alert."""
    runs = list_runs()
    busy = {r["machine_id"] for r in runs if r["status"] not in FINAL}
    started = []
    for m in list_at_risk_machines(top_n=100):
        mid = m.get("machine_id")
        if not m.get("alert") or mid in busy:
            continue
        if recently_handled(mid, m.get("reading_time"), cooldown_hours):
            if verbose:
                print(f"{mid}: alert already covered by a recent work order, skipping.")
            continue
        if recently_failed(mid, runs):
            if verbose:
                print(f"{mid}: last run failed less than {RETRY_MINUTES} min ago, will retry later.")
            continue
        if verbose:
            print(f"Alert on {mid} (risk {m.get('risk')}): starting workflow...", flush=True)
        result = start_alert(mid)          # never raises: failures come back as needs_manual_review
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
            try:
                scan_once(cooldown_hours=args.cooldown_hours)
            except Exception as e:          # e.g. database briefly locked: log it and keep watching
                print(f"Scan failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(args.every)
