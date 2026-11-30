"""Watch saved Kaggle notebook runs and alert locally each time a run stops.

This uses Kaggle's official CLI status command. It cannot observe an interactive
Draft Session's individual cells; save/run a notebook version for API status.
The token stays in KAGGLE_API_TOKEN and is never printed or written by this tool.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time

DEFAULT_KERNEL = "mujtabayaseen/atml-pa-4"
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED"}
STATUS_PATTERN = re.compile(r"KernelWorkerStatus\.([A-Z_]+)")


def parse_status(output: str) -> str:
    match = STATUS_PATTERN.search(output)
    if not match:
        raise ValueError("Kaggle CLI returned no KernelWorkerStatus")
    return match.group(1)


def fetch_status(kernel: str) -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "kaggle", "kernels", "status", kernel],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if completed.returncode:
        details = (completed.stderr or completed.stdout).strip()
        token = os.environ.get("KAGGLE_API_TOKEN", "")
        if token:
            details = details.replace(token, "[REDACTED TOKEN]")
        details = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED TOKEN]", details)
        details = " ".join(details.split())[:700]
        if re.search(r"\b404\b", details) and "Not Found" in details:
            return "NOT_FOUND"
        raise RuntimeError(f"Kaggle status request failed (exit {completed.returncode}): {details or 'no CLI details'}")
    return parse_status(completed.stdout + completed.stderr)


def notify(title: str, message: str, dialog: bool) -> None:
    print(f"\a{title}: {message}", flush=True)
    if dialog and sys.platform == "win32":
        import ctypes
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        ctypes.windll.user32.MessageBoxW(None, message, title, 0x00000040)


def watch(kernel: str, poll_seconds: int, dialog: bool, once: bool = False,
          stop_after_first: bool = False) -> int:
    if importlib.util.find_spec("kaggle") is None:
        raise RuntimeError("Kaggle CLI is missing in this Python environment. Install with: python -m pip install kaggle")
    if not os.environ.get("KAGGLE_API_TOKEN") and not (os.environ.get("KAGGLE_CONFIG_DIR") or ""):
        # A token file may also be configured; the CLI will report auth failures.
        print("KAGGLE_API_TOKEN is unset; Kaggle CLI must already be authenticated.", flush=True)
    status = fetch_status(kernel)
    print(f"{kernel}: latest saved-run status {status}", flush=True)
    if once:
        return 0
    seen_active = status in ACTIVE
    previous = status
    failures = 0
    if status in TERMINAL or status == "NOT_FOUND":
        print("Waiting for a NEW saved run. Interactive Draft Session runs are not visible to this API.", flush=True)
    while True:
        time.sleep(poll_seconds)
        try:
            status = fetch_status(kernel)
            failures = 0
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            failures += 1
            if failures == 3:
                notify("Kaggle monitor disconnected", str(exc), dialog)
            continue
        old_status = previous
        if status != previous:
            print(f"{kernel}: {previous} -> {status}", flush=True)
            previous = status
        if status in ACTIVE or (old_status == "NOT_FOUND" and status in TERMINAL):
            seen_active = True
        if seen_active and status in TERMINAL:
            meaning = {"COMPLETE": "completed", "ERROR": "failed",
                       "CANCEL_ACKNOWLEDGED": "was cancelled", "CANCELLED": "was cancelled",
                       "CANCELED": "was cancelled"}[status]
            notify("Kaggle notebook finished", f"{kernel} {meaning}. Check its Kaggle logs and saved outputs.", dialog)
            if stop_after_first:
                return 0 if status == "COMPLETE" else 1
            seen_active = False
            print("Watching for the next saved run.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default=DEFAULT_KERNEL)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--no-dialog", action="store_true", help="Print only; no Windows popup")
    parser.add_argument("--once", action="store_true", help="Print the latest saved-run status and exit")
    parser.add_argument("--stop-after-first", action="store_true", help="Exit after the next completed or stopped saved run")
    args = parser.parse_args()
    if args.poll_seconds < 10:
        parser.error("--poll-seconds must be at least 10")
    try:
        return watch(args.kernel, args.poll_seconds, not args.no_dialog,
                     args.once, args.stop_after_first)
    except KeyboardInterrupt:
        print("Monitor stopped locally; Kaggle run was not changed.", flush=True)
        return 130
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Monitor error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
