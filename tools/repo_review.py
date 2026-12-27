"""Sequential public GitHub README screening. No credentials, clones or remote execution."""
import argparse
import base64
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from html import escape
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

from tools.arxiv_index import LIBRARY
from tools.repo_inventory import BASE, inventory, screen, survey_priority


HOME = LIBRARY / "repo-review"
MAX_BYTES = 1024 * 1024
INTERVAL = 90
RESERVE = 10
NAME = r"[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?/(?!\.{1,2}/)[a-z0-9._-]{1,100}"
ROUTE = re.compile(rf"/(?:repos/{NAME}|repositories/[0-9]+)/readme", re.I | re.ASCII)


@contextmanager
def exclusive(root):
    """The OS releases this lock on exit, including an interrupted run."""
    with (root / "worker.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def database(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "review.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs(
            url TEXT PRIMARY KEY, path TEXT, priority INTEGER, sources TEXT,
            status TEXT, note TEXT, redirects INTEGER DEFAULT 0, updated REAL,
            body BLOB, blob TEXT, digest TEXT, analysis TEXT, location TEXT);
        CREATE INDEX IF NOT EXISTS pending_order ON jobs(status,priority,url);
        CREATE TABLE IF NOT EXISTS pace(
            id INTEGER PRIMARY KEY, deadline REAL, failures INTEGER, requests INTEGER);
        INSERT OR IGNORE INTO pace VALUES(1,0,0,0);
        CREATE TABLE IF NOT EXISTS history(
            sent REAL, url TEXT, code INTEGER, outcome TEXT, deadline REAL);
    """)
    return db


def seed(db, items):
    with db:
        for item in items:
            url = item["url"]
            path = "/repos/" + url.removeprefix(BASE) + "/readme"
            valid = url.startswith(BASE) and ROUTE.fullmatch(path)
            old = db.execute("SELECT sources,body FROM jobs WHERE url=? AND status='cached'",
                             (url,)).fetchone()
            if old and json.loads(old["sources"]) != item["sources"]:
                analysis = json.dumps(screen(old["body"], item["sources"]))
                db.execute("UPDATE jobs SET analysis=? WHERE url=?", (analysis, url))
            db.execute("""
                INSERT INTO jobs(url,path,priority,sources,status,note) VALUES(?,?,?,?,?,?)
                ON CONFLICT(url) DO UPDATE SET sources=excluded.sources,priority=excluded.priority
            """, (url, path, item["priority"], json.dumps(item["sources"]),
                  "pending" if valid else "manual", "" if valid else "outside GitHub or invalid name"))


def prioritize(root):
    """Only adjust queued ranks. Safe alongside the original worker during a cooldown."""
    changes = []
    with closing(sqlite3.connect((root/"review.sqlite3").resolve().as_uri()+"?mode=rw",
                                 uri=True, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for url, old, sources in db.execute(
                "SELECT url,priority,sources FROM jobs WHERE status='pending'").fetchall():
            rank = survey_priority(url, json.loads(sources))
            if rank is not None and rank < old:
                changes.append((rank, url))
        db.executemany("UPDATE jobs SET priority=? WHERE status='pending' AND url=?", changes)
    return [url for _, url in sorted(changes)]


def get(path):
    if not ROUTE.fullmatch(path):
        raise ValueError("Expected a GitHub README endpoint")
    conn = http.client.HTTPSConnection("api.github.com", timeout=22)
    try:
        conn.request("GET", path, headers={
            "Accept": "application/vnd.github+json", "User-Agent": "DiffusionLiterature/1.0"})
        response = conn.getresponse()
        return (response.status, {k.lower(): v for k, v in response.getheaders()},
                response.read(2 * MAX_BYTES + 1) if response.status == 200 else b"")
    finally:
        conn.close()


def decode(raw):
    if len(raw) > 2 * MAX_BYTES:
        raise ValueError("large API result")
    data = json.loads(raw)
    if (data.get("type") != "file" or data.get("encoding") != "base64"
            or data["size"] > MAX_BYTES):
        raise ValueError("not a small README file")
    body = base64.b64decode("".join(data["content"].split()), validate=True)
    blob = hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()
    if not body or len(body) != data["size"] or blob != data["sha"]:
        raise ValueError("README size or blob mismatch")
    return body, blob, data.get("html_url", "")


def cooldown(now, headers, failures):
    until = now + INTERVAL
    after = headers.get("retry-after", "")
    if after:
        try:
            resume = now + int(after) if after.isdecimal() else parsedate_to_datetime(after).timestamp()
            until = max(until, resume + 1)
        except (TypeError, ValueError, OSError, OverflowError):
            until = max(until, now + 3600)
    try:
        if int(headers.get("x-ratelimit-remaining", RESERVE + 1)) <= RESERVE:
            reset = int(headers.get("x-ratelimit-reset", 0))
            until = max(until, reset + 10 if reset > now else now + 3600)
    except ValueError:
        until = max(until, now + 3600)
    if failures:
        until = max(until, now + 600 * 2 ** (failures - 1))
    return until


def step(db, now, fetch, clock=None):
    row = db.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY priority,url LIMIT 1").fetchone()
    if not row:
        return "done"
    pace = db.execute("SELECT * FROM pace").fetchone()
    if pace["failures"] >= 3:
        return "paused"
    if now < pace["deadline"]:
        return "wait"
    url = row["url"]
    # Reserve the slot *before* the request so an abrupt restart cannot burst.
    with db:
        db.execute("UPDATE pace SET deadline=?,requests=requests+1", (now + INTERVAL,))
    try:
        code, headers, raw = fetch(row["path"])
    except (OSError, http.client.HTTPException):
        code, headers, raw = 0, {}, b""
    finished = clock() if clock else now
    failures = 0
    path = row["path"]
    redirects = row["redirects"]
    body = blob = digest = analysis = location = None
    note = str(code) if code else "connection error"
    if code == 200:
        try:
            body, blob, location = decode(raw)
        except (KeyError, ValueError, TypeError, AttributeError):
            outcome, note = "manual", "invalid or oversized README"
        else:
            digest = hashlib.sha256(body).hexdigest()
            analysis = json.dumps(screen(body, json.loads(row["sources"])))
            outcome = "cached"
    elif code in (301, 302, 307, 308):
        dest = headers.get("location", "").removeprefix("https://api.github.com")
        outcome = "manual"
        if ROUTE.fullmatch(dest) and redirects < 3 and dest != path:
            path, redirects, outcome = dest, redirects + 1, "redirect"
    elif code in (403, 429, 408, 0) or code >= 500:
        failures = pace["failures"] + 1
        outcome = "paused" if failures >= 3 else "retry"
    elif code in (404, 409, 410, 451):
        outcome = "unavailable"
    else:
        outcome = "manual"
    until = cooldown(finished, headers, failures)
    status = "pending" if outcome in ("redirect", "retry", "paused") else outcome
    with db:
        db.execute("""UPDATE jobs SET path=?,status=?,note=?,redirects=?,updated=?,
                   body=?,blob=?,digest=?,analysis=?,location=? WHERE url=?""",
                   (path, status, note, redirects, finished, body, blob, digest, analysis, location, url))
        db.execute("UPDATE pace SET deadline=?,failures=?", (until, failures))
        db.execute("INSERT INTO history VALUES(?,?,?,?,?)", (now, url, code, outcome, until))
    return outcome


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def summary(db, phase):
    pace = db.execute("SELECT * FROM pace").fetchone()
    counts = dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))
    return dict(phase=phase, utc=iso(time.time()), counts=counts,
                total=sum(counts.values()), requests=pace["requests"],
                next_allowed_utc=iso(pace["deadline"]), failures=pace["failures"])


def save(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    # A Windows viewer can briefly hold the destination open without delete sharing.
    for attempt in range(3):
        try:
            tmp.write_text(text, encoding="utf8")
            tmp.replace(path)
            return
        except PermissionError as exc:
            if attempt == 2:
                print(f"Report locked: {path} ({exc}). See review.sqlite3.", file=sys.stderr, flush=True)
            else:
                time.sleep(0.25)


def report(db, root, phase="idle"):
    info = summary(db, phase)
    save(root / "status.json", json.dumps(info, indent=2))
    html = ['<!doctype html><html lang="ru"><meta charset="utf-8">',
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">',
            '<title>Проверка репозиториев</title>',
            '<style>body{font:15px Segoe UI,sans-serif;color:#183449;margin:2em}'
            'table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;'
            'border-bottom:1px solid #dae2e5;overflow-wrap:anywhere}'
            'th{background:#135f5c;color:white;position:sticky;top:0}</style>',
            '<h1>Репозитории из библиотеки</h1>',
            '<p>Кеш содержит README. Темы и совпадения ID найдены автоматически. '
            'Проверка реализации требует чтения исходников.</p>',
            '<p>' + escape(info["utc"]) + ' · ' + escape(phase) + ' · всего ' + str(info["total"]) + '</p>']
    names = dict(cached="В кеше", pending="В очереди", manual="Проверить вручную",
                 unavailable="README недоступен")
    html.append('<p>' + ' · '.join(names[k] + ' ' + str(n) for k, n in info["counts"].items()) + '</p>')
    html.append('<table><tr><th>Проект</th><th>Статус</th><th>Статьи</th>'
                '<th>Совпали ID</th><th>Темы и строки README</th></tr>')
    rows = db.execute("""SELECT url,status,note,sources,analysis FROM jobs
                         ORDER BY status='pending',priority,url""")
    for url, status, note, sources, analysis in rows:
        ids = sorted({s["version"] for s in json.loads(sources) if "version" in s})
        result = json.loads(analysis or "{}")
        topics = result.get("topics", {})
        cells = [url.removeprefix(BASE), names[status] + " " + note, ", ".join(ids),
                 ", ".join(result.get("matched", [])),
                 ", ".join(f"{k} L{n}" for k, n in topics.items())]
        html.append("<tr>" + "".join("<td>" + escape(s) + "</td>" for s in cells) + "</tr>")
    save(root / "index.html", "\n".join(html) + "</table></html>")
    print(json.dumps(info), flush=True)


def work(db, root, fetch, limit=None):
    attempts = 0
    report(db, root, "running")
    while True:
        if (root / "STOP").exists():
            result = "stopped"
            break
        if limit is not None and attempts >= limit:
            result = "batch"
            break
        result = step(db, time.time(), fetch, time.time)
        if result in ("paused", "done"):
            break
        if result == "wait":
            time.sleep(2)
        else:
            attempts += 1
            report(db, root, "running")
    report(db, root, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "run", "status", "stop", "resume", "show", "prioritize"])
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--repo", help="owner/name")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "stop":
        HOME.mkdir(parents=True, exist_ok=True)
        (HOME / "STOP").touch()
        print("Stop requested", HOME)
        return
    if args.action != "init" and not (HOME / "review.sqlite3").is_file():
        parser.error("Run init first")
    if args.action == "prioritize":
        changes = prioritize(HOME)
        print(json.dumps(dict(promoted=len(changes), urls=changes), indent=2))
        return
    if args.action == "status":
        print((HOME / "status.json").read_text(encoding="utf8"))
        return
    if args.action == "show":
        if not args.repo:
            parser.error("Specify --repo owner/name")
        with closing(database(HOME)) as db:
            row = db.execute("SELECT * FROM jobs WHERE url=?", (BASE + args.repo.lower(),)).fetchone()
            if not row:
                parser.error("Unknown project")
            print(json.dumps({k: row[k] for k in row.keys() if k != "body"}))
            if row["body"]:
                for i, line in enumerate(row["body"].decode("utf8", "replace").splitlines(), 1):
                    print(i, json.dumps(line))
        return
    with exclusive(HOME), closing(database(HOME)) as db:
        if args.action == "init":
            seed(db, inventory(args.library, extra=args.extra))
            report(db, HOME, "ready")
            return
        if args.action == "resume":
            (HOME / "STOP").unlink(missing_ok=True)
            with db:
                db.execute("UPDATE pace SET failures=0")
        if work(db, HOME, get, args.limit) == "paused":
            raise SystemExit("Three consecutive failures. Check history before explicit resume.")


if __name__ == "__main__":
    main()
