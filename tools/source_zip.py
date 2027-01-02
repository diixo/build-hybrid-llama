"""Read public source ZIPs as data and publish an isolated snapshot (ADR-0036)."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
import time
from unicodedata import normalize
from urllib.parse import urlsplit
import zipfile

from tools.repo_review import iso


GIB = 1 << 30
RESERVE = 6 * GIB
CHUNK = 256 * 1024
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³])", re.I)
HOSTS = {"github.com": {"github.com", "codeload.github.com"}, "gitlab.com": {"gitlab.com"},
         "gitee.com": {"gitee.com"}}


def check_redirect(url, target):
    loc = urlsplit(target)
    if loc.scheme != "https" or loc.netloc not in HOSTS[urlsplit(url).netloc]:
        raise ValueError("Unexpected archive redirect")


class SpaceError(Exception):
    pass


class Stopped(Exception):
    pass


def guard(root, needed=0, reserve=RESERVE):
    if (root/"STOP").exists():
        raise Stopped()
    if shutil.disk_usage(root).free < reserve + needed:
        raise SpaceError(f"Need {needed} bytes in addition to reserve")


def long_path(p):
    if os.name == "nt" and not str(p).startswith("\\\\?\\"):
        return Path("\\\\?\\" + str(p.absolute()))
    return p


def plain(p):
    st = p.lstat()
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("Unexpected linked path")
    return p


def component(s):
    return (s and s not in (".", "..") and s.casefold() != ".git"
            and s.rstrip(". ") == s and not RESERVED.fullmatch(s.split(".")[0].rstrip())
            and not re.search(r'[\x00-\x1f<>:"/\\|?*]', s)
            and len(s.encode("utf8")) <= 240)


def hashes(stream, write=None, check=None):
    h = sha256()
    n = 0
    while data := stream.read(CHUNK):
        if check and n % (8*1024*1024) == 0:
            check()
        if write:
            write(data)
        h.update(data)
        n += len(data)
    return n, h.hexdigest()


def tree_hash(items):
    return sha256(json.dumps(sorted(items), separators=(",", ":")).encode()).hexdigest()


def destination(root, job, create=False):
    p = plain(root)
    for s in job.folder.split("/"):
        if not component(s):
            raise ValueError("Invalid destination")
        if create and p != root:
            p.mkdir(exist_ok=True)
        if os.path.lexists(p):
            plain(p)
        p = p/s
    return p


def names(entries):
    """Strip one shared wrapper. Disambiguate even on case-insensitive Windows volumes."""
    prefix = None
    used, mapped, seen = set(), {}, set()
    for item in entries:
        raw = item.orig_filename
        parts = raw.removesuffix("/").split("/")
        if (not raw or any(c in raw for c in "\x00\\:") or item.flag_bits & 1
                or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or any(s in ("", ".", "..") or s.rstrip(". ").casefold() == ".git" for s in parts)):
            raise ValueError("Unsafe or unsupported ZIP entry")
        if prefix is None:
            prefix = parts[0]
        kind = stat.S_IFMT(item.external_attr >> 16) if item.create_system == 3 else 0
        if (prefix != parts[0] or (len(parts) == 1 and not item.is_dir())
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR, stat.S_IFLNK)
                or (item.is_dir() and (item.file_size or kind == stat.S_IFLNK))):
            raise ValueError("Expected one repository root with regular members")
        if len(parts) == 1:
            continue
        original = "/".join(parts[1:])
        if original in seen:
            raise ValueError("Duplicate ZIP member")
        seen.add(original)
        local = []
        for i, s in enumerate(parts[1:], 2):
            key = tuple(parts[1:i])
            if key not in mapped:
                name = s
                slot = tuple(local) + (normalize("NFC", name).casefold(),)
                if not component(s) or slot in used:
                    stem = "_file_" + sha256("/".join(key).encode()).hexdigest()[:24]
                    name = stem
                    slot = tuple(local) + (name,)
                    while slot in used:
                        name += "_"
                        slot = tuple(local) + (name,)
                used.add(slot)
                mapped[key] = name
            local.append(mapped[key])
        yield item, original, "/".join(local), kind == stat.S_IFLNK


def revision(comment, final):
    sha = comment.decode("ascii", "replace").strip().lower()
    sha = sha if re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", sha) else ""
    match = re.search(r"/zip/([a-fA-F0-9]{40}|[a-fA-F0-9]{64})$", urlsplit(final).path)
    if match and sha and match[1].lower() != sha:
        raise ValueError("Mismatched commit IDs")
    return sha or (match[1].lower() if match else "")


def publish_directory(tmp, dest, root, reserve):
    # A just-written file can briefly be held without delete sharing on Windows.
    for attempt in range(7):
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        try:
            tmp.rename(dest)
            break
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.125 * 2**attempt)
            guard(root, reserve=reserve)


@contextmanager
def checked_archive(archive, expected_digest):
    with plain(archive).open("rb") as f:
        size, digest = hashes(f)
        if expected_digest is not None and digest != expected_digest:
            raise ValueError("Archive changed before extraction")
        with zipfile.ZipFile(f) as z:
            yield z, size, digest


def unpack(job, root, archive, final, *, reserve=RESERVE, expected_digest=None):
    check_redirect(job.url, final)
    dest = destination(root, job, create=True)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    guard(root, reserve=reserve)
    files, changes, links = [], {}, []
    with (checked_archive(archive, expected_digest) as (z, size, digest),
          TemporaryDirectory(dir=root, prefix=".unpack-") as work):
        rev = revision(z.comment, final)
        entries = z.infolist()
        if len(entries) > 200_000:
            raise ValueError("Too many ZIP members")
        needed = sum(i.file_size + 8192 for i in entries)
        guard(root, needed, reserve)
        tmp = Path(work)/"snapshot"
        src = tmp/"src"
        src.mkdir(parents=True)
        for i, (item, original, name, link) in enumerate(names(entries)):
            if i % 64 == 0:
                guard(root, reserve=reserve)
            target = long_path(src/name)
            if name != original:
                changes[original] = name
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if link:
                links.append(name)  # keep the target string only, never create a symlink
            with z.open(item) as stream, target.open("xb") as f:
                n, h = hashes(stream, f.write, lambda: guard(root, item.file_size, reserve)
                              if f.tell() == 0 else guard(root, reserve=reserve))
            if n != item.file_size:
                raise ValueError("Incomplete member")
            files.append((name, n, h))
        if not files:
            raise ValueError("Empty snapshot")
        meta = dict(url=job.url, archive_url=job.link, resolved_url=final, revision=rev,
                    downloaded_utc=iso(time.time()), zip_bytes=size, zip_sha256=digest,
                    files=len(files), bytes=sum(x[1] for x in files), tree_sha256=tree_hash(files),
                    renamed=changes, links_as_text=links)
        (tmp/"source.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
        guard(root, reserve=reserve)
        publish_directory(tmp, dest, root, reserve)
    return meta


def verify(job, root):
    """Reconcile an existing tree with the receipt, including after an interrupted run."""
    dest = plain(destination(root, job))
    meta = json.loads(plain(dest/"source.json").read_bytes())
    src = long_path(plain(dest/"src"))
    if not isinstance(meta, dict):
        raise ValueError("Invalid snapshot receipt")
    final = meta.get("resolved_url")
    rev = meta.get("revision")
    if not isinstance(final, str) or not isinstance(rev, str):
        raise ValueError("Missing snapshot source or revision")
    check_redirect(job.url, final)
    if (not re.fullmatch("(?:[a-f0-9]{40}|[a-f0-9]{64})?", rev)
            or revision(rev.encode("ascii"), final) != rev):
        raise ValueError("Invalid snapshot revision")
    if (meta.get("url") != job.url or meta.get("archive_url") != job.link or not src.is_dir()
            or not re.fullmatch("[a-f0-9]{64}", meta.get("zip_sha256", ""))):
        raise ValueError("Snapshot is for a different repository")
    files = []
    todo = [src]
    while todo:
        for child in todo.pop().iterdir():
            if len(files) % 64 == 0 and (root/"STOP").exists():
                raise Stopped()
            if plain(child).is_dir():
                todo.append(child)
            else:
                if not child.is_file():
                    raise ValueError("Unexpected non-regular file")
                with child.open("rb") as f:
                    n, h = hashes(f)
                files.append((child.relative_to(src).as_posix(), n, h))
    if (not files or tree_hash(files) != meta["tree_sha256"] or len(files) != meta["files"]
            or sum(x[1] for x in files) != meta["bytes"]):
        raise ValueError("Changed or incomplete snapshot")
    return meta
