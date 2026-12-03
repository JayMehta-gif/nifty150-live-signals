"""Scan pacer: starts the scan workflow on time, because GitHub's own cron
schedule runs hours late or not at all. Runs inside the "Scan pacer"
workflow and uses that run's GITHUB_TOKEN — workflow_dispatch events made with
it do start new runs (GitHub's documented exception).

Timetable (IST, Mon–Fri; holidays are skipped by the scan itself):
  08:30           warm-up (the day's long downloads)
  09:31 … 15:46   a scan one minute after every 15-minute candle closes
  16:05           end-of-day scan
A job may run at most 6 hours, so after PACER_HOURS this run starts a fresh
pacer and exits: the chain carries on through nights and weekends, idle.
"""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
REPO = os.environ["REPO"]
TOKEN = os.environ["GH_TOKEN"]
PACER_HOURS = 5.6          # hand over before GitHub's 6-hour job limit
START = time.time()


def dispatch(workflow, inputs=None):
    body = {"ref": "main", **({"inputs": inputs} if inputs else {})}
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/actions/workflows/{workflow}/dispatches",
        data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "scan-pacer"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            print(f"[{datetime.now(IST):%a %H:%M:%S}] started {workflow} {inputs or ''} (HTTP {r.status})", flush=True)
            return True
    except Exception as e:  # noqa: BLE001
        print(f"[{datetime.now(IST):%a %H:%M:%S}] could not start {workflow}: {e}", flush=True)
        return False


def slots(day):
    """(time, workflow, inputs) for one weekday."""
    d = datetime.combine(day, datetime.min.time(), IST)
    out = [(d.replace(hour=8, minute=30), "live-signals.yml", {"warm": "true"})]
    t = d.replace(hour=9, minute=31)
    while t <= d.replace(hour=15, minute=46):
        out.append((t, "live-signals.yml", None))
        t += timedelta(minutes=15)
    out.append((d.replace(hour=16, minute=5), "live-signals.yml", None))
    return out


def next_slot(now):
    day = now.date()
    for _ in range(8):
        if day.weekday() < 5:
            for t, wf, inp in slots(day):
                if t > now:
                    return t, wf, inp
        day += timedelta(days=1)
    return None


def main():
    print(f"pacer started {datetime.now(IST):%a %d %b %H:%M:%S} IST", flush=True)
    handover = START + PACER_HOURS * 3600
    nxt = next_slot(datetime.now(IST))      # the slot we are waiting for (kept until it fires)
    while True:
        due = nxt[0].timestamp() if nxt else float("inf")
        wake = min(due, handover)
        if wake > time.time():
            time.sleep(min(wake - time.time(), 600))   # wake at least every 10 min to re-check
            continue
        if time.time() >= due:
            dispatch(nxt[1], nxt[2])
            nxt = next_slot(datetime.now(IST))       # strictly after now, so a slot fires once
            continue
        print("handing over to a fresh pacer", flush=True)
        dispatch("pacer.yml")
        return


if __name__ == "__main__":
    sys.exit(main())
