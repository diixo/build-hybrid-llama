"""Prepare a compact, self-contained, offline map of the local PDF library."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.arxiv_index import DB_NAME, LIBRARY, VERSION, RESEARCH, fingerprint, papers
from tools.arxiv_search import related, sources

ABSTRACT = re.compile(r"\bA\s*B\s*S\s*T\s*R\s*A\s*C\s*T\b[\s.:\u2013\u2014-]*", re.I)
METHOD = re.compile(
    r"\b(?:[Ww]e (?:propose|present|introduce|develop|study|investigate|provide|derive|"
    r"explore|demonstrate|show|design)|[Tt]his (?:work|paper|study) "
    r"(?:proposes|presents|introduces|investigates|studies|explores))\b")
INTRO = re.compile(r"\s+(?:(?:1|I)\.?\s+(?i:Introduction)|INTRODUCTION|Keywords|Index Terms)\b")
NOISE = re.compile(r"arXiv:\s*\d|@|https?://|©|[∗*]Equal contribution|Corresponding author", re.I)


def excerpt(text):
    """Take one attributable passage, never synthesize missing information."""
    text = " ".join(text.replace("\x02", "").replace("\xad", "").split())
    header = ABSTRACT.search(text[:2000])
    part = text[header.end():][:1800] if header else text[:2300]
    part = INTRO.split(part, 1)[0] if header else part
    method = METHOD.search(part)
    candidates = []
    if method:
        start = method.start()
        boundary = part.rfind(". ", 0, start) + 2
        if boundary == 1:
            boundary = 0 if header else start
        if start - boundary <= 75 and part[boundary].isupper():
            start = boundary
        candidates.append(part[start:])
    if header:
        candidates.append(part)
    for passage in candidates:
        sentence = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9])", passage, 1)[0].strip()
        if len(sentence) < 32 or len(re.findall("[a-zA-Z]", sentence)) < 20 or NOISE.search(sentence):
            continue
        if len(sentence) > 280:
            sentence = sentence[:279].rsplit(" ", 1)[0].rstrip(",:;") + "…"
        return sentence
    return ""


def card(db, root, paper, version, refs, targets):
    if not re.fullmatch(VERSION, version) or version.split("v")[0] != paper["id"]:
        raise ValueError(f"Invalid local version: {version}")
    file = "pdf/" + version + ".pdf"
    path = root / file
    row = db.execute("SELECT size,mtime,first_row,pages FROM documents WHERE version=?",
                     (version,)).fetchone()
    if not row or not path.is_file() or fingerprint(path) != row[:2]:
        raise ValueError(f"Rebuild the index for {version}")
    text, page = "", 1
    for number, body in db.execute(
            "SELECT page,body FROM pages WHERE rowid BETWEEN ? AND ? ORDER BY rowid",
            (row[2], row[2] + min(row[3], 2) - 1)):
        text = excerpt(body)
        if text:
            page = number
            break
    projects, mentions = [], []
    for ref in refs:
        name = ref["repo"].split("://", 1)[-1].removeprefix("github.com/")
        (mentions if ref["status"] == "candidate" else projects).append(name)
    return dict(version=version, title=paper["title"], author=paper["first_author"],
                year=paper["published"][:4], file=file, pages=row[3], page=page,
                archived=version != paper["version"], core=bool(paper.get("core")),
                question=paper.get("question", ""), targets=sorted(targets),
                tags=paper["tags"], excerpt=text, projects=projects, mentions=mentions)


def cards(db, root, research):
    known, edges, candidates = sources(research)
    docs = {v for v, in db.execute("SELECT version FROM documents")}
    files = {p.stem for p in (root / "pdf").glob("*.pdf")}
    if not docs or docs != files:
        raise ValueError("PDF list and index differ. Run python -m tools.arxiv_index first.")
    by_id = {v.split("v")[0]: v for v in docs}
    if len(by_id) != len(docs):
        raise ValueError("Multiple indexed versions for one ID")
    result = []
    for p in papers(research, "all"):
        key = p["id"]
        version = by_id.get(key)
        if not version:
            continue
        verified = [r for r in edges.get(key, []) if r["version"] == version]
        targets = {t for edge in verified for t in edge["targets"]}
        if "target" in p:
            targets.add(p["target"])
        metadata = candidates[key] if version == p["version"] else []
        refs = related(db, version, verified, metadata, known)
        result.append(card(db, root, p, version, refs, targets))
    if len(result) != len(docs):
        raise ValueError("Catalog does not cover every PDF")
    return result


def render(items):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("{{LIBRARY}}", payload)


def write_catalog(root, items):
    with TemporaryDirectory(dir=root) as temp:
        html = Path(temp) / "catalog.html"
        briefs = Path(temp) / "briefs.jsonl"
        html.write_text(render(items), encoding="utf-8")
        with briefs.open("w", encoding="utf-8") as out:
            for item in items:
                print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=out)
        briefs.replace(root / briefs.name)
        html.replace(root / html.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--research", type=Path, default=RESEARCH)
    args = parser.parse_args()
    db_file = (args.library / DB_NAME).resolve()
    if not db_file.is_file():
        parser.error("Run python -m tools.arxiv_index first.")
    with closing(sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True)) as db:
        items = cards(db, args.library, args.research)
    write_catalog(args.library, items)
    print(args.library / "catalog.html", len(items), "PDFs,",
          sum(bool(x["excerpt"]) for x in items), "excerpts")


if __name__ == "__main__":
    main()
