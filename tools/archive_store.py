"""Store one immutable ZIP and receipt per repository without extracting members."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import zipfile

from tools.repo_review import iso
from tools.source_zip import (CHUNK, Stopped, check_redirect, destination, guard, hashes,
                              plain, publish_directory, revision)


WRITE_LOCK = threading.Lock()


def transfer(stream, target, root, reserve):
    # Network reads overlap. Nobody can spend the same free bytes between
    # the space check and a write, including a copy from the local cache.
    with target.open("xb", buffering=0) as out:
        while chunk := stream.read(CHUNK):
            with WRITE_LOCK:
                guard(root, len(chunk), reserve)
                if out.write(chunk) != len(chunk):
                    raise OSError("Short archive write")
        return out.tell()


def inspect_zip(job, path, final, root, snapshot):
    """Read the central directory and the raw ZIP only. Extraction checks member CRCs."""
    check_redirect(job.url, final)

    def check():
        if (root/"STOP").exists():
            raise Stopped()

    with plain(path).open("rb") as f:
        size, digest = hashes(f, check=check)
        with zipfile.ZipFile(f) as z:
            if not z.infolist():
                raise ValueError("Empty ZIP")
            rev = revision(z.comment, final)
    if snapshot:
        expected = snapshot["revision"]
        if (expected and expected != rev) or (not expected and snapshot["zip_sha256"] != digest):
            raise ValueError("Archive differs from existing snapshot revision")
    return dict(url=job.url, archive_url=job.link, resolved_url=final, revision=rev,
                zip_bytes=size, zip_sha256=digest)


def store_zip(job, root, snapshot, local, fetch, reserve):
    guard(root, reserve=reserve)
    dest = destination(root/"archives", job, create=True)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=root, prefix=".download-") as work:
        tmp = Path(work)/"package"
        tmp.mkdir()
        path = tmp/"source.zip"
        request = job
        if local is not None:
            with plain(local).open("rb") as f:
                transfer(f, path, root, reserve)
            final = job.link
        else:
            if snapshot and snapshot["revision"] and job.url.startswith("https://github.com/"):
                request = replace(job, link=job.url+"/archive/"+snapshot["revision"]+".zip")
            final = fetch(request, path, root, reserve)
        meta = inspect_zip(job, path, final, root, snapshot)
        meta.update(downloaded_utc=iso(time.time()), requested_url=request.link, cached=local is not None)
        with WRITE_LOCK:
            guard(root, 8192, reserve)
            (tmp/"archive.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
        guard(root, reserve=reserve)
        publish_directory(tmp, dest, root, reserve)
    return meta


def verify_zip(job, root, snapshot):
    dest = plain(destination(root/"archives", job))
    meta = json.loads(plain(dest/"archive.json").read_bytes())
    if not isinstance(meta, dict) or not isinstance(meta.get("resolved_url"), str):
        raise ValueError("Invalid archive receipt")
    actual = inspect_zip(job, dest/"source.zip", meta["resolved_url"], root, snapshot)
    if any(meta.get(k) != value for k, value in actual.items()):
        raise ValueError("Changed or misplaced archive")
    return meta
