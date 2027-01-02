"""Save all listed ZIPs before any new source extraction. See ADR-0036."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile
import zlib

from tools.archive_store import store_zip, transfer, verify_zip
from tools.repo_inventory import FIRST, survey_priority
from tools.repo_review import HOME, cooldown, exclusive, iso, save
from tools.source_zip import (GIB, RESERVE, SpaceError, Stopped, check_redirect, component,
                              destination, guard, plain, unpack, verify)


ROOT = HOME.parent/"repos"
INTERVAL = 1.5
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
    received = transfer(response, target, root, reserve)
    if expected is not None and received != expected:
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


def fail_reason(exc):
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}"
    return type(exc).__name__ + " " + str(exc)[:160]


RECOVERABLE = (OSError, ValueError, KeyError, TypeError, RuntimeError, http.client.HTTPException,
               zipfile.BadZipFile, EOFError, zlib.error)


class Collection:
    """Only the coordinator owns the queue, saved state and tabular index."""

    def __init__(self, jobs, root, reserve, workers, retry, resume):
        self.jobs, self.root = jobs, root
        self.reserve, self.workers = reserve, workers
        self.stop = root/"STOP"
        if resume:
            self.stop.unlink(missing_ok=True)
        path = root/"state.json"
        self.state = (json.loads(path.read_bytes()) if path.exists() else
                      dict(deadline=0, failures=0, requests=0, errors={}, attempts={}))
        self.errors = self.state["errors"]
        self.attempts = self.state["attempts"]
        self.deferred = self.state.setdefault("deferred", {})
        if retry:
            self.errors.clear()
            self.attempts.clear()
        if resume:
            self.state["failures"] = 0
            self.deferred.clear()
        self.ready, self.archived = {}, {}
        self.active = {}
        self.backoffs = 0
        self.current = None
        self.last = None
        self.next_index = 0

    def status(self, url):
        if url in self.errors:
            return "failed"
        if url in self.deferred:
            return "waiting_space"
        if url not in self.archived:
            return "pending"
        return "ready" if url in self.ready else "archived"

    def index(self):
        rows = ["url\tfolder\tstatus\trevision\tfiles\tbytes\tzip_sha256\tnote\tarchive_url"
                "\tzip_path\tzip_status\tzip_bytes\tsource_status"]
        for job in self.jobs:
            url = job.url
            src = self.ready.get(url, {})
            arc = self.archived.get(url, {})
            note = self.errors.get(url, self.deferred.get(url, ""))
            fields = [url, job.folder+"/src", self.status(url), (arc or src).get("revision",""),
                      src.get("files",""), src.get("bytes",""), arc.get("zip_sha256",""), note, job.link,
                      "archives/"+job.folder+"/source.zip", "verified" if arc else "missing",
                      arc.get("zip_bytes",""), "ready" if src else "pending"]
            rows.append("\t".join(" ".join(str(f).split()) for f in fields))
        save(self.root/"index.tsv", "\ufeff"+"\n".join(rows)+"\n")
        self.next_index = time.monotonic() + 15

    def report(self, phase, *, final=False):
        state = self.state
        counts = Counter(self.status(j.url) for j in self.jobs)
        current = [j.url for j, _ in self.active.values()]
        if self.current:
            current.append(self.current)
        status = dict(phase=phase, pid=os.getpid(), utc=iso(time.time()), total=len(self.jobs),
                      counts=dict(counts), current=current, last=self.last, reserve_bytes=self.reserve,
                      workers=self.workers, archived=len(self.archived), extracted=len(self.ready),
                      free_bytes=shutil.disk_usage(self.root).free, requests=state["requests"],
                      next_allowed_utc=iso(state["deadline"]), failures=state["failures"])
        publish(self.root, "state.json", state)
        save(self.root/"status.json", json.dumps(status, indent=2, ensure_ascii=False))
        if final or (phase != "verifying" and time.monotonic() >= self.next_index):
            self.index()
        return status

    def reconcile(self):
        for job in self.jobs:
            if self.stop.exists():
                raise Stopped()
            url = job.url
            try:
                if os.path.lexists(destination(self.root, job)):
                    self.current = url
                    self.report("verifying")
                    self.ready[url] = verify(job, self.root)
            except RECOVERABLE as exc:
                self.errors[url] = fail_reason(exc)

            # An edited source tree cannot invalidate a correctly stored ZIP.
            try:
                if os.path.lexists(destination(self.root/"archives", job)):
                    self.current = url
                    self.report("verifying")
                    self.archived[url] = verify_zip(job, self.root, self.ready.get(url))
                    self.attempts.pop(url, None)
                    if url in self.ready:
                        self.errors.pop(url, None)
                        self.deferred.pop(url, None)
            except RECOVERABLE as exc:
                self.errors[url] = fail_reason(exc)
            finally:
                self.current = None

    def failed_download(self, job, exc, queue):
        url, state = job.url, self.state
        code = exc.code if isinstance(exc, HTTPError) else 0
        network = (code in (403,408,429) or code >= 500 if code else
                   isinstance(exc, (URLError, ConnectionError, TimeoutError, http.client.HTTPException)))
        if network:
            headers = {k.lower():v for k,v in (exc.headers or {}).items()} if code else {}
            self.backoffs += 1
            state["failures"] += 1
            self.attempts[url] = self.attempts.get(url,0) + 1
            state["deadline"] = max(state["deadline"], cooldown(time.time(), headers, state["failures"]))
        if network and self.attempts[url] < 3:
            queue.append(job)
        else:
            self.errors[url] = fail_reason(exc)
        self.last = dict(url=url, result="failed" if url in self.errors else "retry", error=fail_reason(exc))

    def space(self, url, exc):
        self.last = dict(url=url, result="low_space", error=str(exc))
        if isinstance(exc, OSError) or shutil.disk_usage(self.root).free <= self.reserve + 64*1024**2:
            return "low_space"
        self.deferred[url] = str(exc)
        return None

    def downloads(self, source, fetch, interval, limit):
        state = self.state
        pending = [j for j in self.jobs if self.status(j.url) == "pending"]
        queue = deque(sorted(pending, key=lambda j: self.attempts.get(j.url, 0)))
        count = 0
        halt = None
        self.report("downloading")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while self.active or queue:
                if self.stop.exists():
                    halt = "stopped"
                elif not halt and state["failures"] >= 3:
                    halt = "paused"
                elif not halt and limit is not None and count >= limit and queue:
                    halt = "batch"

                delay = 1
                if (not halt and queue and len(self.active) < self.workers
                        and not any(f.done() for f in self.active)):
                    job = queue[0]
                    local = cached(source, job)
                    gitlab = job.url.startswith("https://gitlab.com/")
                    deadline = max(state["deadline"], state.get("gitlab_after", 0) if gitlab else 0)
                    delay = 0 if local else deadline - time.time()
                    if delay <= 0:
                        try:
                            guard(self.root, reserve=self.reserve)
                        except SpaceError:
                            halt = "low_space"
                        except Stopped:
                            halt = "stopped"
                        else:
                            queue.popleft()
                            count += 1
                            if not local:
                                state["requests"] += 1
                                state["deadline"] = time.time() + interval
                                if gitlab:
                                    state["gitlab_after"] = time.time() + 13
                            future = pool.submit(store_zip, job, self.root, self.ready.get(job.url),
                                                 local, fetch, self.reserve)
                            self.active[future] = job, self.backoffs
                            self.report("downloading")
                            continue

                if not self.active:
                    if halt:
                        break
                    time.sleep(min(1, delay))
                    continue
                done, _ = wait(self.active, timeout=min(1, max(0, delay)), return_when=FIRST_COMPLETED)
                for future in done:
                    job, generation = self.active.pop(future)
                    url = job.url
                    try:
                        meta = future.result()
                        # A sibling started before a rate limit cannot cancel the new backoff.
                        if generation == self.backoffs:
                            state["failures"] = 0
                        self.archived[url] = meta
                        self.attempts.pop(url, None)
                        self.last = dict(url=url, result="archived", revision=meta["revision"],
                                         zip_bytes=meta["zip_bytes"])
                    except Stopped:
                        halt = "stopped"
                        continue
                    except SpaceError as exc:
                        halt = self.space(url, exc) or halt
                    except RECOVERABLE as exc:
                        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                            halt = self.space(url, exc)
                        else:
                            self.failed_download(job, exc, queue)
                    print(json.dumps(self.last), flush=True)
                if done:
                    self.report("downloading")
        if self.stop.exists():
            return "stopped"
        if halt:
            return halt
        if len(self.archived) != len(self.jobs):
            return "low_space" if self.deferred else "incomplete"
        return None

    def check_all(self):
        # Validate the complete set again, including early downloads in a long run.
        # A missing, corrupt or unavailable ZIP blocks ALL new extraction.
        for job in self.jobs:
            if self.stop.exists():
                raise Stopped()
            self.current = job.url
            self.report("checking_archives")
            try:
                if verify_zip(job, self.root, self.ready.get(job.url)) != self.archived[job.url]:
                    raise ValueError("ZIP receipt changed during collection")
            except RECOVERABLE as exc:
                self.archived.pop(job.url, None)
                self.errors[job.url] = fail_reason(exc)
                return "incomplete"
        return None

    def extract(self):
        for job in self.jobs:
            url = job.url
            if self.status(url) != "archived":
                continue
            self.current = url
            self.report("extracting")
            try:
                arc = self.archived[url]
                path = plain(destination(self.root/"archives", job))/"source.zip"
                self.ready[url] = unpack(job, self.root, path, arc["resolved_url"], reserve=self.reserve,
                                         expected_digest=arc["zip_sha256"])
                self.last = dict(url=url, result="ready", files=self.ready[url]["files"])
            except SpaceError as exc:
                if self.space(url, exc):
                    return "low_space"
            except RECOVERABLE as exc:
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                    return "low_space"
                self.errors[url] = fail_reason(exc)
                self.last = dict(url=url, result="failed", error=self.errors[url])
                try:
                    if verify_zip(job, self.root, None) != self.archived[url]:
                        raise ValueError("ZIP receipt changed before extraction")
                except RECOVERABLE as changed:
                    self.archived.pop(url, None)
                    self.errors[url] = fail_reason(changed)
                    return "incomplete"
            print(json.dumps(self.last), flush=True)
        if len(self.ready) == len(self.jobs):
            return "done"
        return "low_space" if self.deferred else "incomplete"


def run(source=HOME, root=ROOT, *, fetch=download, interval=INTERVAL, limit=None,
        retry=False, resume=False, reserve=RESERVE, workers=4, archives_only=False):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    jobs = plan(source)
    root.mkdir(exist_ok=True, parents=True)
    with exclusive(plain(root)):
        if not resume and (root/"STOP").exists() and (root/"status.json").is_file():
            info = json.loads((root/"status.json").read_bytes())
            info.update(phase="stopped", current=[], utc=iso(time.time()))
            save(root/"status.json", json.dumps(info, indent=2))
            return info
        (root/"archives").mkdir(exist_ok=True)
        plain(root/"archives")
        collection = Collection(jobs, root, reserve, workers, retry, resume)
        try:
            collection.reconcile()
        except Stopped:
            return collection.report("stopped")
        phase = collection.downloads(source, fetch, interval, limit)
        if phase is None:
            try:
                phase = collection.check_all()
                if phase is None:
                    phase = "archived" if archives_only else collection.extract()
            except Stopped:
                phase = "stopped"
        collection.current = None
        return collection.report(phase, final=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "resume", "stop", "status"])
    parser.add_argument("--retry", action="store_true", help="Include previously failed URLs")
    parser.add_argument("--limit", type=int, help="Maximum ZIP jobs to start in this process")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--archives-only", action="store_true", help="Never extract during this run")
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
                      workers=args.workers, archives_only=args.archives_only,
                      limit=args.limit, reserve=args.reserve_gib*GIB)
        print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
