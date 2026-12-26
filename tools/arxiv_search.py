"""Query the local PDF library and its links to code without network access."""
import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.arxiv_index import DB_NAME, LIBRARY, RESEARCH, fingerprint, papers, read_rows


def hits(db, terms, version=None):
    """Literal phrases, combined on a single page. At most one page per paper."""
    if not terms:
        return
    expr = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
    query = """SELECT version,page,snippet(pages,2,'[',']',' ... ',32)
               FROM pages WHERE pages MATCH ?"""
    params = [expr]
    if version:
        row = db.execute("SELECT first_row,pages FROM documents WHERE version=?", (version,)).fetchone()
        if not row:
            return
        query += " AND rowid >= ? AND rowid < ?"
        params.extend([row[0], row[0] + row[1]])
    seen = set()
    for hit in db.execute(query + " ORDER BY rank", params):
        if hit[0] not in seen:
            seen.add(hit[0])
            yield hit


def record(url):
    return {"repo": url, "status": "candidate", "code": [], "pdf": {}, "metadata": False}


def pinned(repo):
    if not repo.get("tree_sha"):
        return []
    return [f"{repo['url']}/blob/{repo['tree_sha']}/{path}" for path in repo["paths"]]


def add_code(item, edge):
    if "code" in edge:
        url = edge["code"]
        item["code"] = [url] + [old for old in item["code"] if old not in (url, url.split("#")[0])]


def related(db, version, verified, candidates, known):
    """A known URL alone does not establish that a project implements this paper."""
    result = {}
    for edge in verified:
        if edge["version"] != version:
            continue
        url = edge["repo"]
        key = url.lower()
        info = known.get(key, {})
        if key not in result:
            result[key] = record(url)
            result[key]["code"] = pinned(dict(info, url=url))
        item = result[key]
        item.update({k: edge[k] for k in ("readme", "symbol", "evidence") if k in edge})
        if "pdf_alias" in edge:
            item["pdf_alias"] = edge["pdf_alias"]
        add_code(item, edge)
        item["status"] = "reviewed" if "code" in edge or item["status"] == "reviewed" else "catalog"
        if info.get("role"):
            item["role"] = info["role"]
    aliases = {item["pdf_alias"].lower(): key for key, item in result.items() if "pdf_alias" in item}
    for url in candidates:
        key = aliases.get(url.lower(), url.lower())
        result.setdefault(key, record(url))["metadata"] = True
    sql = "SELECT url,source,page FROM mentions WHERE version=? ORDER BY page,url,source"
    for url, source, page in db.execute(sql, (version,)):
        key = aliases.get(url.lower(), url.lower())
        item = result.setdefault(key, record(url))
        item["pdf"].setdefault(source, []).append(page)
    return list(result.values())


def sources(research):
    known = {r["url"].lower(): r for r in read_rows(research / "repositories.jsonl")}
    targets = {n["id"]: n["target"] for n in read_rows(research / "reading_notes.jsonl")}
    edges, candidates = defaultdict(list), defaultdict(list)
    for filename in ("paper_to_code.jsonl", "pdf_code_refs.jsonl"):
        for row in read_rows(research / filename):
            row["targets"] = set(row.get("task", []))
            if row["id"] in targets:
                row["targets"].add(targets[row["id"]])
            edges[row["id"]].append(row)
    for row in read_rows(research / "github_candidates.jsonl"):
        candidates[row["id"]].append(row["repository"].rstrip("/"))
    return known, edges, candidates


def projects(known, edges, args):
    """Include standalone tools without assigning them to any publication."""
    items = {}
    for key, row in known.items():
        items[key] = dict(repo=row["url"], readme=row["readme"], role=row["role"],
                          code=pinned(row), tasks=row["task"], versions=[])
    for group in edges.values():
        for edge in group:
            url = edge["repo"]
            item = items.setdefault(url.lower(), dict(repo=url, readme=edge["readme"],
                                    role="", tasks=[], versions=[], code=[]))
            if edge["version"] not in item["versions"]:
                item["versions"].append(edge["version"])
            item["tasks"] = sorted(set(item["tasks"]) | edge["targets"])
            add_code(item, edge)
    for item in items.values():
        if args.target and args.target not in item["tasks"]:
            continue
        if args.repo.lower() not in item["repo"].lower():
            continue
        text = " ".join([item["repo"], item["role"], *item["versions"], *item["code"]])
        if all(term.lower() in text.lower() for term in args.terms):
            yield item


def find(db, args, known, edges, candidates):
    docs = {v: (size, mtime) for v, size, mtime in db.execute("SELECT version,size,mtime FROM documents")}
    chosen = {}
    for p in papers(args.research, "core" if args.core else "all"):
        key = p["id"]
        if args.target and args.target != p.get("target") and not any(
                args.target in edge["targets"] for edge in edges.get(key, [])):
            continue
        chosen[key] = p
    versions = [v for v in docs if v.split("v")[0] in chosen and
                (not args.id or args.id in (v, v.split("v")[0]))]
    if not versions:
        return
    if args.terms:
        rows = hits(db, args.terms, versions[0] if len(versions) == 1 else None)
    else:
        if args.repo:
            direct = {e["version"] for group in edges.values() for e in group
                      if args.repo.lower() in e["repo"].lower()}
            versions.sort(key=lambda v: v not in direct)
        rows = ((v, None, None) for v in versions)
    allowed = set(versions)
    for v, page, snippet in rows:
        if v not in allowed:
            continue
        key = v.split("v")[0]
        p = chosen[key]
        path = args.library / "pdf" / (v + ".pdf")
        if not path.is_file() or fingerprint(path) != docs[v]:
            raise ValueError(f"PDF changed: {path}. Run the indexer again.")
        # Metadata is from the catalog revision, never from a withdrawn fallback.
        same = v == p["version"]
        repos = related(db, v, edges.get(key, []), candidates.get(key, []) if same else [], known)
        if args.repo:
            repos = [r for r in repos if args.repo.lower() in r["repo"].lower()]
            if not repos:
                continue
        yield dict(version=v, catalog_version=p["version"], archived=not same,
                   title=p["title"], pdf=str(path.resolve()), page=page, snippet=snippet,
                   target=p.get("target"), question=p.get("question"), repositories=repos)


def display(item):
    if "repositories" not in item:
        print(item["repo"], *item["tasks"], *item["versions"])
        print(item["role"], item["readme"], *item["code"], sep="\n  ")
        return
    note = " [archive for " + item["catalog_version"] + "]" if item["archived"] else ""
    print(item["version"] + note, item["title"])
    print(" ", item["pdf"])
    if item["page"]:
        print(f"  p. {item['page']}: {item['snippet']}")
    if item["target"]:
        print(" ", item["target"], item["question"])
    if not item["repositories"]:
        print("  No repository links found")
    for ref in item["repositories"]:
        evidence = [f"{k} p.{','.join(map(str, pages))}" for k, pages in ref["pdf"].items()]
        if ref["metadata"]:
            evidence.append("metadata")
        print(f"  [{ref['status']}] {ref['repo']}", *evidence)
        if ref.get("readme"):
            print("   ", ref["readme"])
        for url in ref["code"]:
            print("   ", url)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", nargs="*", help="Literal phrases required on the same page")
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--research", type=Path, default=RESEARCH)
    parser.add_argument("--id", help="arXiv ID with or without version")
    parser.add_argument("--core", action="store_true", help="Only the 92 reading notes")
    parser.add_argument("--repo", default="", help="Filter by repository URL or owner/name")
    parser.add_argument("--target", type=str.upper, help="Reading note or catalog task, e.g. M3 or S04")
    parser.add_argument("--projects", action="store_true", help="Search project records instead of PDFs")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--jsonl", action="store_true")
    parser.add_argument("--export", action="store_true", help="Export all PDF links to the library")
    args = parser.parse_args(argv)
    if args.limit < 1 or (args.projects and (args.core or args.id)):
        parser.error("Use a positive limit. --id and --core apply to PDF search only.")
    if args.export and (args.terms or args.id or args.repo or args.target or args.core or args.projects):
        parser.error("--export is for the full PDF index, use --jsonl for filtered results")
    data = sources(args.research)
    if args.projects:
        return show(projects(*data[:2], args), args)
    db_file = (args.library / DB_NAME).resolve()
    if not db_file.is_file():
        parser.error(f"Missing {db_file}. Run python -m tools.arxiv_index first.")
    with closing(sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        results = find(db, args, *data)
        if not args.export:
            return show(results, args)
        target = args.library / "pdf_repositories.jsonl"
        with TemporaryDirectory(dir=args.library) as temp:
            staged = Path(temp) / target.name
            count = 0
            with staged.open("w", encoding="utf-8") as out:
                for count, result in enumerate(results, 1):
                    print(json.dumps(result, ensure_ascii=False), file=out)
            if not count:
                raise ValueError("Index is empty")
            staged.replace(target)
        print(f"{count} PDFs -> {target}")
        return 0


def show(results, args):
    count = 0
    for count, item in enumerate(results, 1):
        if args.jsonl:
            print(json.dumps(item, ensure_ascii=False))
        else:
            display(item)
        if count == args.limit:
            break
    if not count:
        print("No matches in the current index", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
