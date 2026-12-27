"""Join the local article index, queue, review journal and explicit source pins offline."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from tools.arxiv_index import DB_NAME, RESEARCH, VERSION, fingerprint, read_rows
from tools.repo_inventory import BASE, PAPER, RENAMED, norm
from tools.repo_review import HOME, NAME, save


PINS = RESEARCH.parent / "trajectory_sources.jsonl"
TOPICS = {
    "optimizer": 'muon AND adamw',
    "gradients": '"gradient spikes" OR "gradient spike" OR "training gradients" OR ("gradient clipping" AND "instability")',
    "dynamics": '"training dynamics" AND (attention OR retriev* OR "phase transition")',
    "retrieval": '"associative recall" OR "key value retrieval" OR "induction heads" OR "variable binding" OR "factual recall"',
    "uniform": '"uniform diffusion" OR ("uniform noise" AND ("discrete diffusion" OR "diffusion language"))',
    "masking": '"masked diffusion" OR "masked discrete diffusion" OR "masking schedule" OR "masking ratio"',
    "remask": 'remask* OR "re mask"*',
    "variance": '("gradient variance" OR "loss variance") AND (diffusion OR mask*)',
    "attention": '"attention entropy" OR "attention collapse" OR "attention saturation"',
}
TERMS = r"\b(muon|adamw|uniform diffusion|gradient norm|induction heads|associative recall|training dynamics)\b"


def search(db):
    matches = defaultdict(dict)
    for topic, expr in TOPICS.items():
        for version, page in db.execute(
                "SELECT version,page FROM pages WHERE pages MATCH ? ORDER BY version,page", (expr,)):
            matches[version].setdefault(topic, []).append(page)
    return matches


def classify(sources, matches):
    papers = {}
    for source in sources:
        v = source.get("version")
        if not v:
            continue
        if not re.fullmatch(VERSION, v):
            raise ValueError(f"Unexpected paper version {v}")
        item = papers.setdefault(v, dict(links=[], title="", hits={}))
        if source.get("title"):
            item["title"] = source["title"]
        pages = {p for pp in source.get("pdf", {}).values() for p in pp}
        if pages:
            item["links"] = sorted(set(item["links"]) | pages)
            item["hits"] = matches.get(v, {})
    early, later = set(), set()
    origin = "indirect"
    for item in papers.values():
        if item["links"]:
            if item["links"][0] <= 3:
                origin = "early"
                early.update(item["hits"])
            else:
                if origin == "indirect":
                    origin = "later"
                later.update(item["hits"])
    return dict(origin=origin, papers=papers, early=sorted(early), other=sorted(later-early))


def valid_lines(lines, n):
    for part in lines.split(","):
        pair = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", part)
        if not pair or not int(pair[1]) <= int(pair[2] or pair[1]) <= n:
            return False
    return True


def assess(row, decisions, versions=None, origins=(), scan_terms=True):
    if row["status"] != "cached":
        return dict(state=row["status"])
    if sha256(row["body"]).hexdigest() != row["digest"]:
        raise ValueError(f"README digest mismatch: {row['url']}")
    lines = row["body"].decode("utf8", "replace").splitlines()
    terms = {}
    for i, line in enumerate(lines if scan_terms else (), 1):
        for match in re.finditer(TERMS, line, re.I):
            terms.setdefault(match[0].lower(), i)
    found = [d for d in decisions if d["url"] == row["url"]]
    result = dict(state="stale" if found else "unread", terms=terms, digest=row["digest"])
    for d in reversed(found):
        if versions is not None and not versions:
            linked = not d.get("paper") and d.get("source") in origins
        else:
            linked = d.get("paper") and (versions is None or d["paper"] in versions)
        if (linked and d["digest"] == row["digest"] and d["readme"] == row["location"]
                and all(d.get(k) for k in ("role", "stage", "decision"))
                and valid_lines(d.get("lines") or "", len(lines))):
            result.update(state="reviewed", decision=d)
            break
    return result


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=10)


def build(root, library, pins):
    with closing(readonly(library/DB_NAME)) as db:
        db.execute("BEGIN")
        limits = {}
        for v, size, mtime, pages in db.execute("SELECT version,size,mtime,pages FROM documents"):
            limits[v] = pages
            if (not re.fullmatch(VERSION, v)
                    or fingerprint(library/"pdf"/(v+".pdf")) != (size, mtime)):
                raise ValueError(f"Stale article index: {v}")
        matches = search(db)
    decisions = [d for file in sorted((root/"reviews").glob("*.jsonl")) for d in read_rows(file)]
    # One consistent SELECT. Release the collector database before processing large README files.
    with closing(readonly(root/"review.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        jobs = db.execute("""SELECT url,status,note,priority,sources,body,digest,location
                             FROM jobs ORDER BY priority,url""").fetchall()
    result = {}
    for job in jobs:
        url = job["url"]
        sources = json.loads(job["sources"])
        evidence = classify(sources, matches)
        for v, paper in evidence["papers"].items():
            if any(not 1 <= n <= limits.get(v, 0) for n in paper["links"]):
                raise ValueError(f"Missing paper or page in index: {v}")
        origins = {s["source"] for s in sources if s.get("source")}
        result[url] = dict(url=url, note=job["note"], sources=sources, pins=[],
                           **assess(job, decisions, evidence["papers"], origins), **evidence)
    for pin in pins:
        url, version = pin["url"], pin["version"]
        found = re.fullmatch(rf"(https://github.com/{NAME})/blob/[a-f0-9]{{40}}/[\w./-]+#L[1-9]\d*(?:-L[1-9]\d*)?",
                             pin["code"], re.I | re.ASCII)
        if (not found or norm(found[1]) != url or url not in result
                or version not in result[url]["papers"] or not pin["symbol"] or not pin["note"]):
            raise ValueError(f"Invalid source pin: {url}")
        result[url]["pins"].append(pin)
    return list(result.values())


def render(rows, library):
    text = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    data = json.dumps(dict(rows=rows, stamp=stamp, pdf=(library/"pdf").resolve().as_uri()),
                      ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return text.replace("/*DATA*/", data)


def write_checked(path, text):
    save(path, text)
    if path.read_text(encoding="utf8") != text:
        raise OSError(f"Could not refresh {path}")


def cached_reviews(root):
    """Join only current README revisions with their journal entries, without topic scans."""
    known = defaultdict(list)
    for path in sorted((root/"reviews").glob("*.jsonl")):
        for d in read_rows(path):
            known[d["url"]].append(d)
    with closing(readonly(root/"review.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("""SELECT url,priority,status,sources,location,digest,body,analysis
                                 FROM jobs WHERE status='cached' ORDER BY priority,url"""):
            sources = json.loads(row["sources"])
            versions = {s["version"] for s in sources if s.get("version")}
            origins = {s["source"] for s in sources if s.get("source")}
            decision = None
            if known[row["url"]] and sha256(row["body"]).hexdigest() == row["digest"]:
                decision = assess(row, known[row["url"]], versions, origins, scan_terms=False).get("decision")
            yield dict(row), decision


def local_pins(root):
    pins = [p for file in sorted((root/"code-reviews").glob("*.jsonl")) for p in read_rows(file)]
    for item, decision in cached_reviews(root):
        if decision and decision.get("code_status") == "inspected":
            pin = decision["pin"]
            if pin["url"] != item["url"] or pin["version"] != decision["paper"]:
                raise ValueError("Source pin belongs to a different project or paper")
            pins.append(pin)
    return pins


PROJECT_LINK = re.compile(rf"https?://github\.com/({NAME})(?=[/?#\s)\]<>\"'|,]|$)", re.I | re.ASCII)


GITHUB_PAGES = {"about", "features", "orgs", "settings", "sponsors", "topics", "users", "marketplace"}


def survey_links(root, library):
    """Plain data only. Do not promote externally linked repositories into the download queue."""
    local = defaultdict(list)
    with closing(readonly(library/DB_NAME)) as db:
        for version, in db.execute("SELECT version FROM documents ORDER BY version"):
            local[version.split("v")[0]].append(version)
    with closing(readonly(root/"review.sqlite3")) as db:
        queued = {r[0] for r in db.execute("SELECT url FROM jobs")}
    for row, d in cached_reviews(root):
        if not d or d.get("role") != "survey":
            continue
        references = defaultdict(set)
        for n, line in enumerate(row["body"].decode("utf8", "replace").splitlines(), 1):
            for name in PROJECT_LINK.findall(line):
                if name.split("/")[0].lower() in GITHUB_PAGES:
                    continue
                url = norm(BASE+name.rstrip("."))
                url = RENAMED.get(url, url)
                if url != row["url"] and re.fullmatch(NAME, url.removeprefix(BASE), re.ASCII):
                    references["github", url].add(n)
            for paper in PAPER.findall(line):
                references["arxiv", paper].add(n)
        for (kind, target), lines in sorted(references.items()):
            lookup = dict(local_versions=local[target]) if kind == "arxiv" else dict(queued=target in queued)
            yield dict(url=row["url"], digest=row["digest"], readme=row["location"],
                       kind=kind, target=target, lines=sorted(lines), **lookup)


def refresh(root, library):
    rows = build(root, library, [*read_rows(PINS), *local_pins(root)])
    for name, items in (("evidence", rows), ("survey-links", survey_links(root, library))):
        write_checked(root/(name+".jsonl"), "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in items))
    write_checked(root/"evidence.html", render(rows, library))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=HOME)
    args = parser.parse_args()
    rows = refresh(args.root, args.library)
    print(json.dumps(dict(total=len(rows), origin=Counter(r["origin"] for r in rows),
                          status=Counter(r["state"] for r in rows),
                          registry=sum(any(s.get("code") for s in r["sources"]) for r in rows),
                          pins=sum(bool(r["pins"]) for r in rows),
                          early=Counter(t for r in rows for t in r["early"]),
                          other=Counter(t for r in rows for t in r["other"])), indent=2))


if __name__ == "__main__":
    main()
