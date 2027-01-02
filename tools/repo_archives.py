"""Fetch the explicit repository list one public ZIP at a time. See ADR-0036."""
import argparse
from collections import Counter
from dataclasses import dataclass
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile
import zlib

from tools.repo_inventory import FIRST, survey_priority
from tools.repo_review import HOME, cooldown, exclusive, iso, save
from tools.source_zip import (CHUNK, GIB, RESERVE, SpaceError, Stopped, check_redirect, component,
                              destination, guard, plain, unpack, verify)


ROOT = HOME.parent/"repos"
INTERVAL = 15
PREFERRED = ("vila-lab/awesome-dlms", "liqiiiii/dllm-survey", "pengzhangzhi/open-dllm",
             "sjtu-deng-lab/discrete-diffusion-forcing")


@dataclass(frozen=True)
class Job:
    url: str
    link: str
    folder: str


def archive_url(url):
    m = re.fullmatch(r"https://(github\.com|gitlab\.com|gitee\.com)/([a-zA-Z0-9_.-]+)/([a-zA-Z0-9_.-]+)", url)
    if not m or not all(component(s) for s in m.groups()):
        raise ValueError(f"Invalid repository URL {url!r}")
    host, owner, name = m.groups()
    if host == "github.com":
        return url+"/archive/HEAD.zip"
    if host == "gitlab.com":
        return "https://gitlab.com/api/v4/projects/"+quote(owner+"/"+name, safe="")+"/repository/archive.zip"
    if url == "https://gitee.com/ascend/MindSpeed-MM":
        return url+"/repository/archive/master.zip"
    raise ValueError("Unknown Gitee branch")


def priority(job):
    key = job.folder.split("/", 1)[1].lower()
    if key in PREFERRED:
        return (-10, PREFERRED.index(key))
    survey = survey_priority(job.url, [])
    if survey is not None:
        return (survey, key)
    if key in FIRST:
        return (0, FIRST.index(key))
    return (1 if re.search(r"dllm|diffusion[-_]lm|llada|gidd|mdlm|diffusion[-_]language", key) else 2, key)


def plan(source):
    def lines(file):
        return (source/file).read_text(encoding="utf-8-sig").splitlines()
    jobs, seen = [], set()
    for url, link in zip(lines("all-repositories.txt"), lines("repository-zip-links.txt"), strict=True):
        if archive_url(url) != link or url.casefold() in seen:
            raise ValueError(f"Unmatched or duplicate repository {url!r}")
        seen.add(url.casefold())
        jobs.append(Job(url, link, url.removeprefix("https://")))
    if not jobs:
        raise ValueError("Empty source list")
    return sorted(jobs, key=priority)


class Redirects(HTTPRedirectHandler):
    def __init__(self, url):
        self.url = url

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_redirect(self.url, newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def receive(job, response, target, root, reserve):
    final = response.geturl()
    check_redirect(job.url, final)
    size = response.headers.get("Content-Length")
    expected = None if size is None else int(size)
    if response.status != 200 or (expected is not None and expected < 0):
        raise ValueError("Not a complete HTTP response")
    guard(root, expected or 0, reserve)
    with target.open("xb") as f:
        while chunk := response.read(CHUNK):
            guard(root, len(chunk), reserve)
            f.write(chunk)
        if expected is not None and f.tell() != expected:
            raise http.client.HTTPException("Unexpected response length")
    # Exclude any short-lived signatures and query parameters from the receipt.
    return urlunsplit((*urlsplit(final)[:3], "", ""))


def download(job, target, root, reserve):
    request = Request(job.link, headers={"User-Agent":"DiffusionLiterature/1.0",
                                         "Accept":"application/zip,application/octet-stream"})
    with build_opener(Redirects(job.url)).open(request, timeout=60) as response:
        return receive(job, response, target, root, reserve)


def cached(source, job):
    # Never trust an arbitrary ZIP with the same basename. This sample was pinned
    # independently before the batch and must survive the import unchanged.
    if job.url == "https://github.com/vila-lab/awesome-dlms":
        path = source/"archives/VILA-Lab--Awesome-DLMs--194aa6bd664b1aa22a77ee927fa2351865415e1d.zip"
        if (path.is_file() and plain(path).stat().st_size == 800707
                and hashlib.sha256(path.read_bytes()).hexdigest() ==
                "9c9b98b7e25c89b796e10205c1b1ec3b8a36430c6e3c5de54c680e78bf0de04d"):
            return path
    return None


def publish(root, file, obj):
    temp = root/(file+".tmp")
    with temp.open("w", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for attempt in range(5):
        try:
            temp.replace(root/file)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.125 * 2**attempt)


def job_status(url, ready, errors, deferred):
    if url in ready:
        return "ready"
    if url in errors:
        return "failed"
    return "waiting_space" if url in deferred else "pending"


def index(root, jobs, ready, errors, deferred):
    rows = ["url\tfolder\tstatus\trevision\tfiles\tbytes\tzip_sha256\tnote\tarchive_url"]
    for job in jobs:
        m = ready.get(job.url, {})
        note = errors.get(job.url, deferred.get(job.url, ""))
        state = job_status(job.url, ready, errors, deferred)
        fields = [job.url, job.folder+"/src", state, m.get("revision",""), m.get("files",""),
                  m.get("bytes",""), m.get("zip_sha256",""), note, job.link]
        rows.append("\t".join(" ".join(str(f).split()) for f in fields))
    save(root/"index.tsv", "\ufeff"+"\n".join(rows)+"\n")


def fail_reason(exc):
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}"
    return type(exc).__name__ + " " + str(exc)[:160]


def run(source=HOME, root=ROOT, *, fetch=download, interval=INTERVAL, limit=None,
        retry=False, resume=False, reserve=RESERVE):
    jobs = plan(source)
    root.mkdir(exist_ok=True, parents=True)
    with exclusive(plain(root)):
        stop = root/"STOP"
        if resume:
            stop.unlink(missing_ok=True)
        statefile = root/"state.json"
        state = (json.loads(statefile.read_bytes()) if statefile.exists() else
                 dict(deadline=0, failures=0, requests=0, errors={}, attempts={}))
        errors, attempts = state["errors"], state["attempts"]
        deferred = state.setdefault("deferred", {})
        if retry:
            errors.clear()
            attempts.clear()
        if resume:
            state["failures"] = 0
            deferred.clear()
        ready = {}
        current = None
        last = None

        def report(phase):
            counts = Counter(job_status(j.url, ready, errors, deferred) for j in jobs)
            status = dict(phase=phase, pid=os.getpid(), utc=iso(time.time()), total=len(jobs),
                          counts=dict(counts), current=current, last=last, reserve_bytes=reserve,
                          free_bytes=shutil.disk_usage(root).free, requests=state["requests"],
                          next_allowed_utc=iso(state["deadline"]), failures=state["failures"])
            publish(root, "state.json", state)
            save(root/"status.json", json.dumps(status, indent=2, ensure_ascii=False))
            return status

        if stop.exists():
            if (root/"status.json").is_file():
                info = json.loads((root/"status.json").read_bytes())
                info.update(phase="stopped", current=None, utc=iso(time.time()))
                save(root/"status.json", json.dumps(info, indent=2))
                return info
            return report("stopped")
        # Reconcile renamed directories even if the worker stopped before updating the index.
        for job in jobs:
            try:
                if os.path.lexists(destination(root, job)):
                    current = job.url
                    report("verifying")
                    ready[job.url] = verify(job, root)
                    deferred.pop(job.url, None)
                    errors.pop(job.url, None)
                    attempts.pop(job.url, None)
            except Stopped:
                return report("stopped")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                errors[job.url] = fail_reason(exc)
            if stop.exists():
                return report("stopped")
        current = None
        index(root, jobs, ready, errors, deferred)
        report("running")
        queue = [j for j in jobs if job_status(j.url, ready, errors, deferred) == "pending"]
        queue.sort(key=lambda j: attempts.get(j.url, 0))
        count = 0
        phase = "done"
        while queue:
            if stop.exists():
                phase = "stopped"
                break
            if state["failures"] >= 3:
                phase = "paused"
                break
            if limit is not None and count >= limit:
                phase = "batch"
                break
            job = queue[0]
            url = job.url
            current = url
            try:
                guard(root, reserve=reserve)
                local = cached(source, job)
                if local is None and time.time() < state["deadline"]:
                    time.sleep(min(1, max(0, state["deadline"]-time.time())))
                    continue
                queue.pop(0)
                count += 1
                if local is not None:
                    report("importing")
                    meta = unpack(job, root, local, job.link, reserve=reserve)
                else:
                    state["requests"] += 1
                    state["deadline"] = time.time() + interval
                    report("downloading")
                    with tempfile.TemporaryDirectory(dir=root, prefix=".download-") as work:
                        tmp = Path(work)/"source.zip"
                        final = fetch(job, tmp, root, reserve)
                        report("extracting")
                        meta = unpack(job, root, tmp, final, reserve=reserve)
                ready[url] = meta
                attempts.pop(url, None)
                state["failures"] = 0
                last = dict(url=url, result="ready", revision=meta["revision"], files=meta["files"])
            except Stopped:
                phase = "stopped"
                break
            except SpaceError as exc:
                last = dict(url=url, result="low_space", error=str(exc))
                if shutil.disk_usage(root).free <= reserve + 64*1024**2:
                    phase = "low_space"
                    break
                # A single large snapshot need not block smaller ones in this pass.
                deferred[url] = str(exc)
                if queue and queue[0] == job:
                    queue.pop(0)
            except (OSError, http.client.HTTPException, ValueError, RuntimeError, zipfile.BadZipFile,
                    EOFError, zlib.error) as exc:
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                    phase = "low_space"
                    break
                code = exc.code if isinstance(exc, HTTPError) else 0
                network = (code in (403,408,429) or code >= 500 if code else
                           isinstance(exc, (URLError, ConnectionError, TimeoutError, http.client.HTTPException)))
                if network:
                    headers = {k.lower():v for k,v in (exc.headers or {}).items()} if code else {}
                    state["failures"] += 1
                    attempts[url] = attempts.get(url,0)+1
                    state["deadline"] = max(state["deadline"], cooldown(time.time(), headers, state["failures"]))
                else:
                    state["failures"] = 0
                if network and attempts[url] < 3:
                    queue.append(job)
                else:
                    errors[url] = fail_reason(exc)
                last = dict(url=url, result="failed" if url in errors else "retry", error=fail_reason(exc))
            current = None
            report("running")
            index(root, jobs, ready, errors, deferred)
            print(json.dumps(last), flush=True)
        if phase == "done" and len(ready) != len(jobs):
            phase = "low_space" if deferred else "incomplete"
        return report(phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "resume", "stop", "status"])
    parser.add_argument("--retry", action="store_true", help="Include previously failed URLs")
    parser.add_argument("--limit", type=int, help="Maximum jobs to start in this process")
    parser.add_argument("--reserve-gib", type=int, default=RESERVE//GIB)
    args = parser.parse_args()
    if args.reserve_gib < 1 or (args.limit is not None and args.limit <= 0):
        parser.error("Expected positive limits")
    if args.action == "stop":
        (ROOT/"STOP").touch()
        print("Stop requested", ROOT)
    elif args.action == "status":
        print((ROOT/"status.json").read_text(encoding="utf8"))
    else:
        outcome = run(retry=args.retry, resume=args.action=="resume",
                      limit=args.limit, reserve=args.reserve_gib*GIB)
        print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
