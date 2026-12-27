import base64
import hashlib
import json
from pathlib import Path

import pytest


def payload(text=b"# Method\nUniform diffusion\nhttps://arxiv.org/abs/2506.13759v5"):
    return json.dumps({
        "type": "file", "encoding": "base64", "path": "README.md",
        "size": len(text), "content": base64.b64encode(text).decode(),
        "sha": hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest(),
        "html_url": "https://github.com/org/model/blob/main/README.md",
    }).encode()


def queue(tmp_path, urls=("https://github.com/org/model",)):
    from tools import repo_review as rr
    db = rr.database(tmp_path)
    rr.seed(db, [{"url": u, "priority": 1, "sources": [{"version": "2506.13759v5"}]}
                 for u in urls])
    return db


def state(db):
    return dict(db.execute("select * from jobs order by priority,url limit 1").fetchone())


def test_inventory_covers_aliases_references_and_unrelated_links(tmp_path):
    from tools.repo_inventory import inventory
    p = tmp_path / "pdf_repositories.jsonl"
    refs = [dict(repo="https://github.com/LiQiiiii/Awesome-Discrete-Diffusion-LLM_MLLM",
                 status="candidate", pdf={"annotation": [1]}, metadata=True),
            dict(repo="https://github.com/Black-Forest-Labs/flux",
                 status="candidate", pdf={"text": [20]}, metadata=False)]
    p.write_text(json.dumps(dict(version="2506.13759v5", title="A survey",
                                 repositories=refs)) + "\n", encoding="utf8")
    extra = tmp_path / "more.jsonl"
    extra.write_text(json.dumps(dict(repo="https://github.com/LIQiiiii/DLLM-Survey.git",
                                    source="second list")) + "\n", encoding="utf8")
    jobs = {x["url"]: x for x in inventory(tmp_path, extra=extra)}
    hit = jobs["https://github.com/liqiiiii/dllm-survey"]
    assert any(s.get("pdf") == {"annotation": [1]} for s in hit["sources"])
    assert any(s.get("source") == "second list" for s in hit["sources"])
    assert "https://github.com/liqiiiii/awesome-discrete-diffusion-llm_mllm" not in jobs
    assert "https://github.com/lamm-mit/diffusionllm" in jobs
    assert "https://github.com/aim-uofa/dllm-midtruth" in jobs
    assert hit["priority"] < jobs["https://github.com/black-forest-labs/flux"]["priority"]


@pytest.mark.parametrize("url", ["https://github.com/fake/..", "https://github.com/a/b?x",
                                   "https://gitlab.com/name/project", "https://bad.test/org/repo",
                                   "https://github.com/abc_x/163.com"])
def test_other_addresses_are_retained_without_network(tmp_path, url):
    from tools import repo_review as rr
    db = queue(tmp_path, (url,))
    assert state(db)["status"] == "manual"
    assert rr.step(db, 400, lambda _: pytest.fail("must stay offline")) == "done"


def test_readme_is_not_a_code_review_and_resume_is_offline(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    calls = []
    def get(path):
        calls.append(path)
        return 200, {}, payload()
    assert rr.step(db, 100, get) == "cached"
    row = state(db)
    assert calls == ["/repos/org/model/readme"]
    assert row["status"] == "cached" and "2506.13759" in row["analysis"]
    assert "uniform" in row["analysis"].lower() and row["body"].startswith(b"# Method")
    assert len(row["blob"]) == 40 and len(row["digest"]) == 64
    db.close()
    db = queue(tmp_path)
    assert rr.step(db, 300, get) == "done" and len(calls) == 1
    rr.report(db, tmp_path)
    result = json.loads((tmp_path / "status.json").read_bytes())
    assert result["counts"] == {"cached": 1}
    assert (tmp_path / "index.html").is_file()


def test_corrupt_or_large_files_are_not_cached(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    bad = json.loads(payload())
    bad["sha"] = "a" * 40
    assert rr.step(db, 100, lambda _: (200, {}, json.dumps(bad).encode())) == "manual"
    assert state(db)["body"] is None
    with pytest.raises(ValueError):
        rr.decode(payload(b"x" * (rr.MAX_BYTES + 1)))


def test_html_and_readme_links_are_inert(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    raw = b"# <script>x</script>\nhttps://github.com/other/payload\nhttps://arxiv.org/abs/2506.137590"
    rr.step(db, 100, lambda _: (200, {}, payload(raw)))
    rr.report(db, tmp_path)
    assert "<script>" not in (tmp_path / "index.html").read_text(encoding="utf8")
    assert json.loads(state(db)["analysis"])["matched"] == []
    assert rr.step(db, 500, lambda _: pytest.fail("unexpected expansion")) == "done"


@pytest.mark.parametrize("code", [403, 429])
def test_wait_survives_restart_and_obeys_both_headers(tmp_path, code):
    from tools import repo_review as rr
    db = queue(tmp_path)
    response = code, {"retry-after": "900", "x-ratelimit-remaining": "0",
                      "x-ratelimit-reset": "2800"}, b""
    assert rr.step(db, 1000, lambda _: response) == "retry"
    db.close()
    db = rr.database(tmp_path)
    assert rr.step(db, 2799, lambda _: pytest.fail("too soon")) == "wait"
    assert rr.step(db, 3000, lambda _: (200, {}, payload())) == "cached"


def test_success_keeps_a_shared_quota_reserve_and_404_is_terminal(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path, ("https://github.com/a/b", "https://github.com/c/d"))
    h = {"x-ratelimit-remaining": "7", "x-ratelimit-reset": "3600"}
    assert rr.step(db, 100, lambda _: (404, h, b"")) == "unavailable"
    assert rr.step(db, 3599, lambda _: pytest.fail("no quota")) == "wait"
    assert rr.step(db, 3700, lambda _: (200, {}, payload())) == "cached"
    assert rr.step(db, 4000, lambda _: pytest.fail("duplicate")) == "done"


def test_redirect_is_paced_and_cannot_change_host(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    def redirect(target):
        return lambda _: (301, {"location": target}, b"")
    assert rr.step(db, 100, redirect("https://api.github.com/repositories/123/readme")) == "redirect"
    assert rr.step(db, 189, lambda _: pytest.fail("unpaced")) == "wait"
    assert rr.step(db, 200, redirect("https://bad.test/repositories/123/readme")) == "manual"
    assert state(db)["body"] is None


def test_repeated_connection_failure_pauses_queue(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    def failure(path):
        raise TimeoutError()
    assert [rr.step(db, t, failure) for t in (100, 5000, 10000)] == ["retry", "retry", "paused"]
    assert state(db)["status"] == "pending"
    assert rr.step(db, 20000, lambda _: pytest.fail("hard pause")) == "paused"


def test_stop_before_start_and_single_worker(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    with rr.exclusive(tmp_path):
        with pytest.raises(OSError):
            with rr.exclusive(tmp_path):
                pytest.fail("duplicated worker")
    (tmp_path / "STOP").touch()
    assert rr.work(db, tmp_path, lambda _: pytest.fail("stopped")) == "stopped"
    assert state(db)["status"] == "pending"


def test_busy_report_never_stops_the_worker(tmp_path, monkeypatch, capsys):
    from tools import repo_review as rr
    db = queue(tmp_path)
    def busy(*args):
        raise PermissionError("reader")
    monkeypatch.setattr(Path, "replace", busy)
    monkeypatch.setattr(rr.time, "sleep", lambda _: None)
    assert rr.work(db, tmp_path, lambda _: (200, {}, payload()), 1) == "batch"
    assert state(db)["status"] == "cached"
    assert "locked" in capsys.readouterr().err


def test_refresh_preserves_cache_and_recomputes_paper_match(tmp_path):
    from tools import repo_review as rr
    db = queue(tmp_path)
    rr.step(db, 100, lambda _: (200, {}, payload()))
    assert json.loads(state(db)["analysis"])["matched"] == ["2506.13759"]
    rr.seed(db, [dict(url=state(db)["url"], priority=1, sources=[dict(version="2401.11111v1")])])
    assert json.loads(state(db)["analysis"])["matched"] == []
    assert rr.step(db, 300, lambda _: pytest.fail("redownload")) == "done"


@pytest.mark.parametrize("headers", [{"retry-after": "bad"}, {"x-ratelimit-remaining": "0",
                                           "x-ratelimit-reset": "?"}, {"x-ratelimit-remaining": "bad"}])
def test_bad_quota_headers_cannot_trigger_an_immediate_retry(tmp_path, headers):
    from tools import repo_review as rr
    db = queue(tmp_path)
    assert rr.step(db, 100, lambda _: (503, headers, b"")) == "retry"
    assert rr.step(db, 3650, lambda _: pytest.fail("invalid quota information")) == "wait"


def test_cooldown_stop_is_seen_without_another_request(tmp_path, monkeypatch):
    from tools import repo_review as rr
    db = queue(tmp_path)
    rr.step(db, 1000, lambda _: (403, {"retry-after": "300"}, b""))
    monkeypatch.setattr(rr.time, "time", lambda: 1005)
    monkeypatch.setattr(rr.time, "sleep", lambda _: (tmp_path / "STOP").touch())
    assert rr.work(db, tmp_path, lambda _: pytest.fail("early retry")) == "stopped"
    assert db.execute("select count(*) from history").fetchone()[0] == 1


def test_does_not_follow_urls_outside_the_readme_endpoint():
    from tools import repo_review as rr
    for bad in ("//example.com", "/repos/x/../readme", "/repos/x/y/readme?ref=branch",
                "/repos/a/x/y/readme", "/repos/org/project/contents"):
        with pytest.raises(ValueError):
            rr.get(bad)


def test_survey_rank_uses_project_not_owner_or_citation_and_preserves_normal_order(tmp_path):
    from tools.repo_inventory import BASE, inventory, survey_priority
    refs = [dict(repo=BASE+"o/"+name, status="candidate", pdf={"annotation": [n]}, metadata=False)
            for name, n in [("plain", 1), ("cited", 4), ("diffusion-lm-papers", 4)]]
    (tmp_path/"pdf_repositories.jsonl").write_text(json.dumps(
        dict(version="2506.13759v5", title="A survey of language models", repositories=refs))+"\n", encoding="utf8")
    jobs = {x["url"]: x["priority"] for x in inventory(tmp_path)}
    assert jobs[BASE+"o/diffusion-lm-papers"] < jobs[BASE+"o/plain"] < 0 < jobs[BASE+"o/cited"]
    assert jobs[BASE+"liqiiiii/dllm-survey"] < jobs[BASE+"xrazymee/shared-causal-binding-interface"]
    assert survey_priority(BASE+"o/awesome-text-diffusion", []) < survey_priority(BASE+"o/awesome_vision", []) < 0
    assert survey_priority(BASE+"bansky-cl/diffusion-nlp-paper-arxiv", []) < 0
    assert survey_priority(BASE+"taylorjocelyn/diffusion-model-quantization", []) < 0
    for name in ("survey/model", "o/awesomebump", "o/method"):
        assert survey_priority(BASE+name, [{"source": "Survey README.md L1"}]) is None


def test_live_priority_changes_only_pending_ranks_without_bypassing_quota(tmp_path):
    from tools import repo_review as rr
    base = "https://github.com/o/"
    db = queue(tmp_path, tuple(base+n for n in ("alpha", "beta", "video-survey", "awesome-dllm")))
    with db:
        db.execute("UPDATE jobs SET priority=40")
        db.execute("UPDATE jobs SET status='unavailable' WHERE url=?", (base+"video-survey",))
        db.execute("UPDATE jobs SET status='cached',body=? WHERE url=?", (b"ok", base+"alpha"))
        db.execute("UPDATE pace SET deadline=900,requests=11,failures=1")
    def rows():
        return [dict(r) for r in db.execute("SELECT * FROM jobs ORDER BY url")]
    expected = rows()
    pace = dict(db.execute("SELECT * FROM pace").fetchone())
    assert rr.prioritize(tmp_path) == [base+"awesome-dllm"]
    assert rr.prioritize(tmp_path) == []
    assert dict(db.execute("SELECT * FROM pace").fetchone()) == pace
    assert db.execute("SELECT count(*) FROM history").fetchone()[0] == 0
    assert state(db)["priority"] < 0
    expected[1]["priority"] = state(db)["priority"]
    assert rows() == expected
    assert rr.step(db, 800, lambda *_: pytest.fail("too soon")) == "wait"
    requests = []
    rr.step(db, 901, lambda path: (requests.append(path) or (200, {}, payload())))
    assert requests == ["/repos/o/awesome-dllm/readme"]
    db.close()
