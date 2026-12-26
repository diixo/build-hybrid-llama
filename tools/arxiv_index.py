"""Build a resumable, local-only FTS5 index of versioned PDFs and outbound Git links."""
import argparse
import ctypes
import json
import re
import shutil
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "docs" / "gptr-diffusion" / "research"

LIBRARY = ROOT / ".arxiv"
RETRIES = ROOT / "todo" / "arxiv_retry.txt"
DB_NAME = "search.sqlite3"
VERSION = r"[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]*"


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def papers(research, scope):
    index = {}
    for row in read_rows(research / "arxiv_index.jsonl"):
        identifier = row["id"]
        version = row["version"]
        if not (re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]*", version)
                and version.split("v")[0] == identifier):
            raise ValueError(f"Invalid version for {identifier}: {version}")
        if identifier in index:
            raise ValueError(f"Duplicate arXiv ID: {identifier}")
        index[identifier] = {
            **row, "url": f"https://arxiv.org/abs/{version}",
            "pdf": f"https://export.arxiv.org/pdf/{version}",
        }
    ordered = []
    for note in read_rows(research / "reading_notes.jsonl"):
        identifier = note["id"]
        if identifier not in index:
            raise ValueError(f"Missing or repeated reading note ID: {identifier}")
        ordered.append({
            **index.pop(identifier), "question": note["question"],
            "target": note["target"], "core": True,
        })
    if scope == "pilot":
        return ordered[:12]
    if scope == "all":
        ordered.extend(index.values())
    return ordered


def alternatives(path):
    result = {}
    for url in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(rf"https://arxiv\.org/pdf/({VERSION})", url.strip())
        if not match or match[1].split("v")[0] in result:
            raise ValueError(f"Invalid or duplicate fallback: {url}")
        result[match[1].split("v")[0]] = match[1]
    return result


def resolve(folder, version, fallbacks):
    path = folder / (version + ".pdf")
    alt = fallbacks.get(version.split("v")[0])
    if not path.is_file() and alt:
        path = folder / (alt + ".pdf")
    return path if path.is_file() else None


REPO = re.compile(
    r"(?<![\w./@:-])(?:https?://)?(?:www\.)?"
    r"(github\.com|gitlab\.com|codeberg\.org|bitbucket\.org)/"
    r"([a-z0-9_.-]+)/([a-z0-9_.-]+)", re.I | re.ASCII)


def links(text, annotations):
    """Extract candidate project roots. Never follow embedded actions or URLs."""
    text = re.sub(r"(?<=[/_-])[ \t]*\r?\n\s*", "", text)
    refs = set()
    for origin, values in (("annotation", annotations), ("text", [text])):
        for s in values:
            for match in REPO.finditer(s):
                if origin == "annotation" and match.start() != 0:
                    continue
                host, owner, repo = match.groups()
                repo = repo.rstrip(".").removesuffix(".git")
                if not repo or owner.strip(".") == "" or owner.lower() in {
                        "orgs", "users", "topics", "features", "sponsors", "search"}:
                    continue
                refs.add((f"https://{host.lower()}/{owner}/{repo}", origin))
    return sorted(refs)


def validate_stamp(version, text):
    stamp = re.search(rf"arXiv:\s*({VERSION})\b", text, re.I)
    if stamp and stamp[1] != version and not re.search(
            rf"arXiv:\s*{re.escape(version)}\b", text, re.I):
        raise ValueError(f"Check PDF version: found {stamp[1]} instead of {version}")


def annotations(doc, page):
    import pypdfium2.raw as raw

    pos, link = ctypes.c_int(), raw.FPDF_LINK()
    while raw.FPDFLink_Enumerate(page, ctypes.byref(pos), ctypes.byref(link)):
        action = raw.FPDFLink_GetAction(link)
        if action and raw.FPDFAction_GetType(action) == raw.PDFACTION_URI:
            size = raw.FPDFAction_GetURIPath(doc, action, None, 0)
            if 1 < size <= 32768:
                buf = ctypes.create_string_buffer(size)
                raw.FPDFAction_GetURIPath(doc, action, buf, size)
                yield buf.value.decode("utf8", errors="replace").strip()


def extract(path):
    import pypdfium2 as pdfium

    content = []
    try:
        with closing(pdfium.PdfDocument(str(path))) as doc:
            for n in range(len(doc)):
                with closing(doc[n]) as page, closing(page.get_textpage()) as tp:
                    raw = tp.get_text_bounded()
                    if n == 0:
                        validate_stamp(path.stem, raw)
                    text = " ".join(raw.split())
                    content.append((text, links(raw, annotations(doc, page))))
        if not any(body for body, _ in content):
            raise ValueError("PDF has no extractable text")
        return content, None
    except (OSError, ValueError, pdfium.PdfiumError) as exc:
        return [], str(exc)


def schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
            version TEXT PRIMARY KEY, size INTEGER, mtime INTEGER,
            first_row INTEGER, pages INTEGER);
        CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(
            version UNINDEXED, page UNINDEXED, body, tokenize='unicode61');
        CREATE TABLE IF NOT EXISTS mentions(
            version TEXT, page INTEGER, url TEXT COLLATE NOCASE, source TEXT,
            PRIMARY KEY(version, page, url, source));
    """)


def discard(db, version):
    old = db.execute("SELECT first_row,pages FROM documents WHERE version=?", (version,)).fetchone()
    if old:
        first, count = old
        db.execute("DELETE FROM pages WHERE rowid >= ? AND rowid < ?", (first, first + count))
        db.execute("DELETE FROM mentions WHERE version=?", (version,))
        db.execute("DELETE FROM documents WHERE version=?", (version,))


def replace(db, version, fingerprint, content):
    discard(db, version)
    if not content:
        raise ValueError("Empty document")
    for page, (body, refs) in enumerate(content, 1):
        cursor = db.execute("INSERT INTO pages VALUES(?,?,?)", (version, page, body))
        if page == 1:
            db.execute("INSERT INTO documents VALUES(?,?,?,?,?)",
                       (version, *fingerprint, cursor.lastrowid, len(content)))
        db.executemany("INSERT OR IGNORE INTO mentions VALUES(?,?,?,?)",
                       [(version, page, url, source) for url, source in refs])


def fingerprint(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def build(db, root, queue, fallbacks, jobs):
    folder = root / "pdf"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    saved = {v: (s, t) for v, s, t in db.execute("SELECT version,size,mtime FROM documents")}
    present = {}
    missing = []
    for paper in queue:
        path = resolve(folder, paper["version"], fallbacks)
        if path:
            present[path.stem] = (path, fingerprint(path))
        else:
            missing.append(paper["version"])
    if not present:
        raise ValueError(f"No matching PDF files in {folder}")
    todo = [(p, fp) for v, (p, fp) in present.items() if saved.get(v) != fp]
    print(f"Local {len(present)}, to index {len(todo)}, missing {len(missing)}: {missing[:10]}", flush=True)
    with db:
        for version in saved.keys() - present.keys():
            discard(db, version)
    failed = 0
    # PDFium is not thread-safe. Bound the number of queued PDFs and use one DB writer.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batch = 8 * jobs
        for offset in range(0, len(todo), batch):
            if shutil.disk_usage(root).free < 768 * 1024**2:
                raise SystemExit("Low disk space. Free space and rerun to resume.")
            group = todo[offset:offset + batch]
            results = pool.map(extract, (path for path, _ in group))
            with db:
                for (path, fp), (content, error) in zip(group, results):
                    if error or fp != fingerprint(path):
                        discard(db, path.stem)
                        print("ERROR", path.name, error or "changed during scan", flush=True)
                        failed += 1
                    else:
                        replace(db, path.stem, fp, content)
            print(f"Processed {offset + len(group)}/{len(todo)}, failed {failed}", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--research", type=Path, default=RESEARCH)
    parser.add_argument("--retry-list", type=Path, default=RETRIES)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    with closing(sqlite3.connect(args.library / DB_NAME, timeout=30)) as db:
        schema(db)
        failed = build(db, args.library, papers(args.research, "all"),
                       alternatives(args.retry_list), args.jobs)
        print("Indexed PDFs, pages:", db.execute("SELECT count(*),sum(pages) FROM documents").fetchone())
        return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
