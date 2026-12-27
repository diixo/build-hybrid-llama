"""Offline evidence map for S06. No network and no collector writes."""
from hashlib import sha256
import sqlite3

import pytest


def test_topic_matches_are_page_and_version_specific_not_author_claims():
    from tools.repo_evidence import classify, search
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE pages USING fts5(version UNINDEXED,page UNINDEXED,body)")
    v, fallback = "2506.13759v5", "2506.13759v4"
    db.executemany("INSERT INTO pages VALUES (?,?,?)", [
        (v, 7, "Muon and AdamW"), (fallback, 3, "Muon"), (fallback, 4, "AdamW"),
        (fallback, 9, "Induction heads"), (v, 11, "Muon and AdamW")])
    matches = search(db)
    early = dict(version=v, pdf={"text": [3], "annotation": [1, 3]}, title="Other")
    late = dict(version=fallback, pdf={"annotation": [9]}, title="Older")
    meta = dict(version=v, source="metadata")
    record = classify([meta, early, early, late], matches)
    assert record["early"] == ["optimizer"]
    assert record["other"] == ["retrieval"]
    assert record["papers"][v]["links"] == [1, 3]
    assert record["papers"][v]["hits"]["optimizer"] == [7, 11]
    assert "optimizer" not in record["papers"][fallback]["hits"]
    assert not classify([meta, late], matches)["early"]
    assert not classify([meta], matches)["other"]
    assert classify([late], matches)["origin"] == "later"
    assert classify([dict(source="catalog")], matches)["origin"] == "indirect"


def test_readme_requires_digest_matching_decision_and_cites_line_numbers():
    from tools.repo_evidence import assess
    raw = b"# Example\nMuon\nAdamW\n"
    h = sha256(raw).hexdigest()
    decision = dict(url="u", digest=h, lines="1,2-3", role="candidate", stage="S06",
                    readme="r", decision="Read this", paper="2506.13759v5")
    row = dict(status="cached", body=raw, url="u", digest=h, location="r")
    assert assess(row, [])["state"] == "unread"
    assert assess(row, [dict(decision, url="v")])["state"] == "unread"
    assert assess(row, [dict(decision, digest="old")])["state"] == "stale"
    assert assess(row, [dict(decision, lines="1-4")])["state"] == "stale"
    result = assess(row, [decision])
    assert result["state"] == "reviewed" and result["decision"] == decision
    assert result["terms"] == {"muon": 2, "adamw": 3}
    for status in ("manual", "unavailable", "pending"):
        assert assess(dict(row, status=status), [decision])["state"] == status
    with pytest.raises(ValueError, match="digest"):
        assess(dict(row, body=raw+b"!"), [decision])


def test_offline_map_covers_every_job_and_keeps_code_and_cached_reviews_separate(tmp_path):
    from tools import repo_review as rr
    from tools.repo_evidence import build, render
    db = rr.database(tmp_path)
    urls = ["https://github.com/a/b", "https://github.com/d/e", "https://gitlab.com/a/d"]
    version = "2601.10000v1"
    payload = "</script><script>alert(0)</script>"
    rr.seed(db, [dict(url=u, priority=i, sources=[dict(version=version, title=payload,
                 pdf={"annotation": [1]}, original=u)]) for i, u in enumerate(urls)])
    db.close()
    before = (tmp_path/"review.sqlite3").read_bytes()
    library = tmp_path / "lib"
    (library/"pdf").mkdir(parents=True)
    pdf = library/"pdf"/(version+".pdf")
    pdf.write_bytes(b"sample")
    with sqlite3.connect(library/"search.sqlite3") as f:
        f.execute("CREATE TABLE documents(version,size,mtime,first_row,pages)")
        f.execute("INSERT INTO documents VALUES(?,?,?,?,?)", (version, 6, pdf.stat().st_mtime_ns, 1, 1))
        f.execute("CREATE VIRTUAL TABLE pages USING fts5(version UNINDEXED,page UNINDEXED,body)")
        f.execute("INSERT INTO pages VALUES(?,?,?)", (version, 1, "Muon AND AdamW"))
    pin = dict(url=urls[1], version=version, symbol="project.step", note="mixed",
               code=urls[1]+"/blob/"+"a"*40+"/train.py#L12")
    rows = build(tmp_path, library, [pin])
    assert len(rows) == 3 and sorted(x["url"] for x in rows) == urls
    keyed = {r["url"]: r for r in rows}
    assert keyed[urls[0]]["pins"] == []
    assert keyed[urls[1]]["pins"] == [pin] and keyed[urls[1]]["state"] == "pending"
    assert keyed[urls[2]]["state"] == "manual"
    assert (tmp_path/"review.sqlite3").read_bytes() == before
    page = render(rows, library)
    assert payload not in page and "Content-Security-Policy" in page
    assert all(u in page for u in urls) and version in page
    with pytest.raises(ValueError):
        build(tmp_path, library, [dict(pin, url=urls[0])])
    with pytest.raises(ValueError):
        build(tmp_path, library, [dict(pin, code="javascript:example()")])
    with sqlite3.connect(library/"search.sqlite3") as f:
        f.execute("UPDATE documents SET pages=0")
    with pytest.raises(ValueError, match="index"):
        build(tmp_path, library, [])
    with sqlite3.connect(library/"search.sqlite3") as f:
        f.execute("DELETE FROM documents")
    with pytest.raises(ValueError, match="index"):
        build(tmp_path, library, [])
    with sqlite3.connect(library/"search.sqlite3") as f:
        f.execute("INSERT INTO documents VALUES(?,?,?,?,?)", (version, 6, pdf.stat().st_mtime_ns, 1, 1))
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="index"):
        build(tmp_path, library, [])


def test_reports_a_locked_map_instead_of_claiming_it_is_current(tmp_path, monkeypatch):
    from tools import repo_evidence as ev
    dst = tmp_path/"evidence.html"
    dst.write_text("old", encoding="utf8")
    monkeypatch.setattr(ev, "save", lambda *args: None)
    with pytest.raises(OSError):
        ev.write_checked(dst, "new")


def test_cached_url_for_another_paper_is_not_a_review_of_this_link():
    from tools.repo_evidence import assess
    body = b"one line"
    digest = sha256(body).hexdigest()
    row = dict(status="cached", url="u", body=body, location="l", digest=digest)
    decision = dict(url="u", paper="2501.12345v2", digest=digest, decision="inspect",
                    role="candidate", readme="l", stage="S06", lines="1")
    assert assess(row, [decision], {"2501.12345v1"})["state"] == "stale"
    assert assess(row, [decision], {"2501.12345v2"})["state"] == "reviewed"


def test_catalog_only_entry_requires_the_actual_origin_instead_of_a_paper():
    from tools.repo_evidence import assess
    body = b"catalog link"
    digest = sha256(body).hexdigest()
    row = dict(status="cached", url="u", body=body, location="l", digest=digest)
    source = "survey@rev README L14"
    review = dict(url="u", source=source, digest=digest, decision="out of scope",
                  role="candidate", readme="l", stage="exclude", lines="1")
    assert assess(row, [review], set(), {source})["state"] == "reviewed"
    assert assess(row, [review], set(), {"other"})["state"] == "stale"
    assert assess(row, [dict(review, paper="2601.10000v1")], set(), {source})["state"] == "stale"
    assert assess(row, [review], {"2601.10000v1"}, {source})["state"] == "stale"


def test_evidence_cards_name_the_paper_behind_decisions_and_code():
    from pathlib import Path
    from tools import repo_evidence as ev
    html = Path(ev.__file__).with_suffix(".html").read_text(encoding="utf8")
    assert "r.decision.paper" in html and "r.decision.source" in html
    assert "pin.version" in html


def test_masking_policy_and_training_variance_match_separate_pdf_pages():
    from tools.repo_evidence import search
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(version UNINDEXED,page UNINDEXED,body)")
        db.executemany("INSERT INTO pages VALUES ('a',?,?)", [
            (1, "masked discrete diffusion"), (2, "remasking"), (3, "Re-masked tokens"),
            (4, "masking schedule"), (5, "gradient variance"), (6, "diffusion"),
            (7, "loss variance of masked diffusion"), (8, "diffusion and gradient variance"),
            (9, "masking ratio"), (10, "training loss variance in classification"),
            (11, "remask"), (12, "masking noise")])
        hits = search(db)["a"]
    assert hits["masking"] == [1, 4, 7, 9]
    assert hits["remask"] == [2, 3, 11]
    assert hits["variance"] == [7, 8]


def test_map_distinguishes_missing_source_links_from_readme_queue():
    from pathlib import Path
    from tools import repo_evidence as ev
    html = Path(ev.__file__).with_suffix(".html").read_text(encoding="utf8")
    for k in ("masking", "remask", "variance"):
        assert k + ':"' in html
    assert 'value="unverified"' in html
    assert 'scope==="unverified" && (r.pins.length || r.sources.some(s=>s.code))' in html
