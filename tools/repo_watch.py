"""Consume newly cached README files on Windows directory notifications, with catch-up."""
import argparse
import ctypes
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from tools import repo_analyze as analysis
from tools import repo_evidence as evidence
from tools.repo_review import HOME, exclusive, iso, save


INFINITE = 0xFFFFFFFF
BACKOFF = (60, 300)


class Notifications:
    """Subscribe before taking a snapshot. Rearm before returning from each wakeup."""
    def __init__(self, root):
        if os.name != "nt":
            raise OSError("Continuous mode requires Windows")
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, args, result in (
            ("FindFirstChangeNotificationW", [wt.LPCWSTR, wt.BOOL, wt.DWORD], wt.HANDLE),
            ("FindNextChangeNotification", [wt.HANDLE], wt.BOOL),
            ("FindCloseChangeNotification", [wt.HANDLE], wt.BOOL),
            ("WaitForSingleObject", [wt.HANDLE, wt.DWORD], wt.DWORD),
        ):
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = args, result
        # File names, sizes and writes. No recursion into analysis/ or reviews/.
        self.handle = self.api.FindFirstChangeNotificationW(str(root.resolve()), False, 1 | 8 | 16)
        if self.handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.api.FindCloseChangeNotification(self.handle)

    def wait(self, milliseconds):
        result = self.api.WaitForSingleObject(self.handle, milliseconds)
        if result == 258:  # WAIT_TIMEOUT, only for a retry after a known error
            return False
        if result != 0 or not self.api.FindNextChangeNotification(self.handle):
            raise ctypes.WinError(ctypes.get_last_error())
        return True


def consume(root, library, events, invoke=analysis.ask, *, once=False, fetch=None, refresh=None):
    work = root/"analysis"
    work.mkdir(exist_ok=True)
    stop = root/"STOP_ANALYSIS"
    retries, failed = {}, {}
    completed = cli_errors = 0
    todo = []
    snapshot_failures = 0
    last = previous = map_error = snapshot_error = None

    def status(phase, current=None):
        nonlocal previous
        code = sum("previous" in item for item in todo)
        data = dict(phase=phase, pid=os.getpid(), completed=completed,
                    pending=None if snapshot_error else len(todo)-code,
                    code_waiting=None if snapshot_error else code, snapshot_error=snapshot_error,
                    parked=sum(n > len(BACKOFF) for n, _ in retries.values()),
                    current=current, last=last, errors=list(failed.values()), map_error=map_error,
                    inspect_code=bool(fetch), code_paused=(work/"PAUSE_CODE").exists())
        if data != previous:
            save(work/"state.json", json.dumps(dict(utc=iso(time.time()), **data), indent=2))
            previous = data
        return phase

    def key(item):
        return item["url"], item["digest"], "previous" in item

    while True:
        try:
            todo = analysis.pending(root, include_code=bool(fetch))
            code_delay = analysis.code_delay(root) if fetch else 0
        except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
            snapshot_error = type(exc).__name__
            snapshot_failures += 1
            if stop.exists():
                return status("stopped")
            if once:
                return status("failed")
            if snapshot_failures >= 3:
                stop.touch()
                return status("paused")
            status("retrying")
            events.wait(1000 if snapshot_failures == 1 else 5000)
            continue
        snapshot_failures, snapshot_error = 0, None
        live = {key(row) for row in todo}
        for k in retries.keys()-live:
            del retries[k], failed[k]
        if stop.exists():
            return status("stopped")

        now = time.monotonic()
        def due(row):
            retry = retries.get(key(row), (0, 0))[1]
            return max(retry, now+code_delay) if "previous" in row else retry

        ready = next((row for row in todo if due(row) <= now), None)
        if not ready:
            if once:
                return status("failed" if failed or todo else "batch")
            status("waiting")
            deadline = min(map(due, todo), default=float("inf"))
            timeout = INFINITE if deadline == float("inf") else max(1, int((deadline-now)*1000))
            if not events.wait(timeout):
                # The next snapshot will retry only failed work whose delay has elapsed.
                for k, (count, retry) in retries.items():
                    if retry <= deadline and retry != float("inf"):
                        retries[k] = (count, 0)
            continue

        k = key(ready)
        status("checking_code" if k[2] else "reviewing", ready["url"])
        try:
            decision = analysis.process(root, library, ready, invoke, fetch)
        except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired, sqlite3.Error) as exc:
            count = retries.get(k, (0, 0))[0]+1
            delay = BACKOFF[count-1] if count <= len(BACKOFF) else float("inf")
            retries[k] = (count, time.monotonic()+delay)
            message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
            failed[k] = dict(url=k[0], digest=k[1], attempts=count, error=message[:180])
            cli_errors = cli_errors+1 if isinstance(exc, (RuntimeError, subprocess.TimeoutExpired)) else 0
            if cli_errors >= 3:
                stop.touch()
                return status("paused")
            continue

        cli_errors = 0
        completed += 1
        last = dict(url=k[0], digest=k[1], code_status=decision["code_status"], utc=iso(time.time()))
        if refresh:
            try:
                refresh(root, library)
                map_error = None
            except (OSError, ValueError, sqlite3.Error) as exc:
                # The validated journal entry is durable. Do not bill another analysis to rebuild a map.
                map_error = type(exc).__name__
        # Drain new commits, including any that arrived while Codex or refresh was running.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "stop", "status"))
    parser.add_argument("--root", type=Path, default=HOME)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--inspect-code", action="store_true")
    parser.add_argument("--once", action="store_true", help="Process current backlog without waiting")
    args = parser.parse_args()
    root = args.root
    work = root/"analysis"
    stop = root/"STOP_ANALYSIS"
    if args.action == "status":
        print((work/"state.json").read_text("utf8"))
        return
    if args.action == "stop":
        stop.touch()
        print("Analysis stop requested")
        return
    if not (root/"review.sqlite3").is_file() or not args.library or not (args.library/"search.sqlite3").is_file():
        parser.error("Need initialized repo_review data and --library with an indexed PDF collection")
    work.mkdir(exist_ok=True)
    with exclusive(work):
        if args.action == "resume":
            stop.unlink(missing_ok=True)
        if stop.exists():
            raise SystemExit("Analysis stopped. Check state before explicit resume.")
        kwargs = dict(fetch=analysis.fetch_source if args.inspect_code else None, refresh=evidence.refresh)
        if args.once:
            result = consume(root, args.library, None, once=True, **kwargs)
        else:
            with Notifications(root) as events:
                result = consume(root, args.library, events, **kwargs)
        if result in ("paused", "failed"):
            raise SystemExit(f"Analysis {result}. Check {work/'state.json'} before continuing.")


if __name__ == "__main__":
    main()
