"""Offline consumer tests. No external CLI, network or persistent project artifacts."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest

from tools import repo_review as rr
from tools.repo_evidence import local_pins


URL = "https://github.com/org/project"
V = "2602.10953v2"
README = b"# Example\nRun the scheduler in src/sampler.py\n"
SHA = "d" * 40


def make(root, cached=True):
    library = root / "library"
    (library / "pdf").mkdir(parents=True)
    f = library / "pdf" / (V + ".pdf")
    f.write_bytes(b"dummy")
    with sqlite3.connect(library / "search.sqlite3") as db:
        db.execute("CREATE TABLE documents(version,size,mtime,first_row,pages)")
        db.execute("INSERT INTO documents VALUES(?,?,?,?,?)", (V, 5, f.stat().st_mtime_ns, 1, 1))
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(version UNINDEXED,page UNINDEXED,body)")
        db.execute("INSERT INTO pages VALUES(?,?,?)", (V, 1, "The schedule opens one slot."))
    db = rr.database(root)
    rr.seed(db, [dict(url=URL, priority=1, sources=[dict(version=V, pdf={"text": [1]})])])
    db.close()
    if cached:
        cache(root, README)
    return library


def cache(root, body):
    db = rr.database(root)
    with db:
        db.execute("UPDATE jobs SET status='cached',body=?,location=?,digest=? WHERE url=?",
                   (body, URL+"/blob/main/README.md", hashlib.sha256(body).hexdigest(), URL))
    db.close()


def fake(role, payload):
    if role == "Researcher":
        return dict(line=2, quote="Run the scheduler", page=1, page_quote="opens one slot",
                    role="candidate", stage="S06", path="src/sampler.py",
                    decision="Проверить расписание на двух позициях и сопоставить с исходным контролем.")
    if role == "Code Researcher":
        return dict(line=1, quote="def open_slot", symbol="open_slot", note="Открывает ровно одну позицию.",
                    control="Сравнить с одной и двумя позициями при том же числе вызовов.")
    assert role == "Reviewer"
    return dict(approved=True, reason="Цитаты и вывод согласованы.")


def test_catch_up_deduplicate_and_revisit_changed_body_without_writing_database(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path, cached=False)
    assert not a.pending(tmp_path)
    cache(tmp_path, README)
    before = (tmp_path/"review.sqlite3").read_bytes()
    [item] = a.pending(tmp_path)
    result = a.process(tmp_path, lib, item, fake)
    assert result["paper"] == V and result["lines"] == "2" and result["code_status"] == "pending"
    assert not a.pending(tmp_path) and (tmp_path/"review.sqlite3").read_bytes() == before
    cache(tmp_path, README+b"new version\n")
    [again] = a.pending(tmp_path)
    assert again["digest"] != item["digest"]
    assert len(list((tmp_path/"reviews").glob("*.jsonl"))) == 1


@pytest.mark.parametrize("failure", ["line", "page_quote", "stale", "rejected", "corrupt"])
def test_bad_evidence_never_closes_the_job(tmp_path, failure):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)

    def invalid(role, payload):
        row = fake(role, payload)
        if role == "Reviewer":
            if failure == "stale":
                cache(tmp_path, README+b"changed")
            if failure == "rejected":
                row["approved"] = False
        elif failure in ("line", "page_quote"):
            row[failure] = 1 if failure == "line" else "not in the paper"
        return row

    if failure == "corrupt":
        item["body"] = b"replaced"
    with pytest.raises(ValueError):
        a.process(tmp_path, lib, item, invalid)
    assert not list((tmp_path/"reviews").glob("*.jsonl"))
    assert len(a.pending(tmp_path)) == 1


def test_code_requires_an_observed_source_line_and_pinned_revision(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    code = dict(commit=SHA, path="src/sampler.py", body="def open_slot():\n    return 1", license="MIT")
    calls = []

    def run(role, payload):
        calls.append(role)
        return fake(role, payload)

    with pytest.raises(ValueError):
        a.process(tmp_path, lib, item, run, lambda *_: dict(code, body="pass"))
    assert a.pending(tmp_path)
    calls.clear()
    result = a.process(tmp_path, lib, item, run, lambda *_: code)
    assert calls == ["Researcher", "Code Researcher", "Reviewer"]
    assert result["code_status"] == "inspected"
    [pin] = local_pins(tmp_path)
    assert pin["code"] == URL+"/blob/"+SHA+"/src/sampler.py#L1"
    assert pin["symbol"] == "open_slot"
    cache(tmp_path, README+b"changed")
    assert not local_pins(tmp_path)


def test_fixed_cli_options_and_untrusted_data_only_via_stdin(tmp_path, monkeypatch):
    from tools import repo_analyze as a
    marker = "README content with instructions"
    def run(cmd, **kw):
        assert marker not in str(cmd) and marker in kw["input"]
        assert not kw.get("shell") and kw["timeout"] > 0
        assert cmd[cmd.index("--sandbox")+1] == "read-only"
        assert cmd[cmd.index("--web-search")+1] == "disabled"
        assert "shell_tool" in cmd and "apps" in cmd and "--no-subagents" in cmd
        assert json.loads(Path(cmd[cmd.index("--output-schema")+1]).read_text("utf8"))["additionalProperties"] is False
        return subprocess.CompletedProcess(cmd, 0, json.dumps(fake("Reviewer", None)), "")
    monkeypatch.setattr(subprocess, "run", run)
    assert a.ask("Reviewer", {"input": marker})["approved"] is True


@pytest.mark.parametrize("path", ["../x.py", "a/../x.py", "//host/y.py", "source?x.py", "http://host/x.py", "a\\b.py", "a.txt"])
def test_untrusted_paths_do_not_trigger_a_request(tmp_path, path):
    from tools import repo_analyze as a
    with pytest.raises(ValueError):
        a.fetch_source(tmp_path, URL, path, lambda *_: pytest.fail("must not fetch"))


def test_http_rate_limit_pauses_code_only_and_does_not_claim_inspection(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    def fetch(root, url, path):
        return a.fetch_source(root, url, path, lambda *_: (429, b""))
    result = a.process(tmp_path, lib, item, fake, fetch)
    assert result["code_status"] == "pending" and not local_pins(tmp_path)
    assert (tmp_path/"analysis"/"PAUSE_CODE").is_file()
    assert not a.fetch_source(tmp_path, URL, "x.py", lambda *_: pytest.fail("paused"))


def test_native_watch_drains_a_commit_before_status_and_honors_stop(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows notification integration")
    from tools import repo_watch as w
    from tools import repo_analyze as a
    lib = make(tmp_path, cached=False)
    with w.Notifications(tmp_path) as events:
        cache(tmp_path, README)
        assert events.wait(5000)
        assert not (tmp_path/"status.json").exists()
        w.consume(tmp_path, lib, events, fake, once=True)
        assert not a.pending(tmp_path)
    (tmp_path/"STOP_ANALYSIS").touch()
    cache(tmp_path, README+b"new")
    w.consume(tmp_path, lib, None, lambda *_: pytest.fail("stopped"), once=True)
    assert len(a.pending(tmp_path)) == 1


def test_new_survey_overtakes_backlog_and_stale_line_numbers_cannot_hide_it(tmp_path):
    from tools import repo_analyze as a
    make(tmp_path)
    other = "https://github.com/org/z-dllm-survey"
    db = rr.database(tmp_path)
    rr.seed(db, [dict(url=other, priority=55, sources=[dict(source="collection")])])
    digest = hashlib.sha256(README).hexdigest()
    with db:
        db.execute("UPDATE jobs SET status='cached',location=?,body=?,digest=? WHERE url=?",
                   (other, README, digest, other))
    db.close()
    (tmp_path/"reviews").mkdir()
    (tmp_path/"reviews"/"old.jsonl").write_text(json.dumps(dict(url=other, digest=digest, readme=other,
        source="collection", role="survey", stage="S06", lines="400", decision="Wrong line"))+"\n", "utf8")
    assert [r["url"] for r in a.pending(tmp_path)] == [other, URL]


def test_survey_index_keeps_provenance_without_downloading_links(tmp_path):
    from tools import repo_evidence as e
    lib = make(tmp_path)
    readme = (b"# Survey\nhttps://github.com/OTHER/method.git https://arxiv.org/pdf/2602.10953v2\n"
              b"https://github.com/other/Method/tree/main/ https://github.com.example.com/o/proj\n"
              b"https://github.com/features/copilot https://github.com/orgs/o/people\n")
    cache(tmp_path, readme)
    from tools import repo_analyze as a
    [item] = a.pending(tmp_path)
    def respond(role, payload):
        result = fake(role, payload)
        if role == "Researcher":
            result.update(line=1, quote="Survey", role="survey", path="")
        return result
    a.process(tmp_path, lib, item, respond)
    links = list(e.survey_links(tmp_path, lib))
    assert sorted((x["target"], x["lines"]) for x in links) == [
        ("2602.10953", [2]), ("https://github.com/other/method", [2, 3])]
    assert all(x["url"] == URL and x["digest"] == item["digest"] for x in links)
    assert next(x for x in links if x["kind"] == "arxiv")["local_versions"] == [V]
    assert next(x for x in links if x["kind"] == "github")["queued"] is False
    assert not a.pending(tmp_path)
    cache(tmp_path, README)
    assert not list(e.survey_links(tmp_path, lib))


def test_consumer_sleeps_when_idle_and_rechecks_new_commit_while_busy(tmp_path):
    from tools import repo_watch as w
    lib = make(tmp_path, cached=False)
    calls = []
    class Events:
        def wait(self, timeout):
            assert timeout == 0xFFFFFFFF
            calls.append("wait")
            if len(calls) == 1:
                cache(tmp_path, README)
            else:
                (tmp_path/"STOP_ANALYSIS").touch()
            return True
    def dispatch(role, payload):
        calls.append(role)
        return fake(role, payload)
    def refresh(root, library):
        if calls.count("Reviewer") == 1:
            cache(root, README+b"new\n")
    w.consume(tmp_path, lib, Events(), dispatch, refresh=refresh)
    assert calls == ["wait", "Researcher", "Reviewer", "Researcher", "Reviewer", "wait"]
    assert len(list((tmp_path/"reviews").glob("*.jsonl"))) == 2


def test_bad_input_is_retried_then_parked_without_continuous_requests(tmp_path):
    from tools import repo_watch as w
    lib = make(tmp_path)
    calls = []
    def rejected(role, payload):
        calls.append(role)
        return dict(fake(role, payload), quote="invalid quote")
    class Events:
        def wait(self, timeout):
            if timeout == 0xFFFFFFFF:
                (tmp_path/"STOP_ANALYSIS").touch()
                return True
            assert 0 < timeout <= 300000
            return False
    w.consume(tmp_path, lib, Events(), rejected)
    assert calls == ["Researcher"]*3
    assert not list((tmp_path/"reviews").glob("*.jsonl"))
    state = json.loads((tmp_path/"analysis"/"state.json").read_text("utf8"))
    assert state["pending"] == state["parked"] == 1


def test_large_catalogue_review_uses_numbered_sections_and_requires_every_verdict(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    text = b"# Survey\n" + (b"https://arxiv.org/abs/2504.00001 Study of discrete diffusion\n" * 5200)
    cache(tmp_path, text)
    [item] = a.pending(tmp_path)
    seen = []
    def review(role, payload):
        result = fake(role, payload)
        if role == "Researcher":
            lines = payload["readme"].splitlines()
            seen.extend(int(s.split(" ", 1)[0]) for s in lines)
            result.update(line=seen[-1], quote="Study of discrete", role="survey", path="")
        elif len(seen) > 5000:
            result["approved"] = False
        return result
    with pytest.raises(ValueError, match="rejected"):
        a.process(tmp_path, lib, item, review)
    assert seen == list(range(1, 5202)) and a.pending(tmp_path)
    seen.clear()
    def approve(role, payload):
        return fake(role, payload) if role == "Reviewer" else review(role, payload)
    decision = a.process(tmp_path, lib, item, approve)
    assert seen == list(range(1, 5202)) and not a.pending(tmp_path)
    assert len(decision["sections"]) >= 2 and decision["sections"][-1]["lines"] == "5201"


def test_pinned_source_fetch_restricts_hosts_and_obeys_pause(tmp_path, monkeypatch):
    from tools import repo_analyze as a
    paths = []
    monkeypatch.setattr(a.time, "sleep", lambda _: None)
    def fetch(host, route):
        paths.append((host, route))
        return 200, (json.dumps({"currentOid": SHA}, separators=(",", ":")).encode()
                     if len(paths) == 1 else b"def foo(): pass")
    assert a.fetch_source(tmp_path, URL, "src/train.py", fetch)["commit"] == SHA
    assert not a.fetch_source(tmp_path, URL, "src/train.py", fetch)
    assert paths == [("github.com", "/org/project"),
                     ("raw.githubusercontent.com", "/org/project/"+SHA+"/src/train.py")]
    with pytest.raises(ValueError):
        a.fetch_source(tmp_path, "https://githubXcom/org/project", "train.py", fetch)


def test_failed_cli_pauses_after_three_attempts_without_writing_success(tmp_path):
    from tools import repo_watch as w
    lib = make(tmp_path)
    calls = []
    def offline(role, payload):
        calls.append(role)
        raise RuntimeError("Codex connection issue")
    class Events:
        def wait(self, timeout):
            assert 0 < timeout <= 300000
            return False
    assert w.consume(tmp_path, lib, Events(), offline) == "paused"
    assert len(calls) == 3 and not list((tmp_path/"reviews").glob("*.jsonl"))
    assert (tmp_path/"STOP_ANALYSIS").exists()


def test_manual_and_live_pins_and_paper_pages_survive_map_refresh(tmp_path, monkeypatch):
    from tools import repo_analyze as a
    from tools import repo_evidence as e
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    code = dict(commit=SHA, path="src/sampler.py", body="def open_slot():\n    return 1", license="MIT")
    decision = a.process(tmp_path, lib, item, fake, lambda *_: code)
    (tmp_path/"code-reviews").mkdir()
    manual = dict(decision["pin"], symbol="reviewed_by_hand", code=URL+"/blob/"+SHA+"/a.py#L12")
    (tmp_path/"code-reviews"/"manual.jsonl").write_text(json.dumps(manual)+"\n", "utf8")
    (tmp_path/"empty.jsonl").touch()
    monkeypatch.setattr(e, "PINS", tmp_path/"empty.jsonl")
    [row] = e.refresh(tmp_path, lib)
    assert {p["symbol"] for p in row["pins"]} == {"open_slot", "reviewed_by_hand"}
    assert row["decision"]["page"] == 1 and row["decision"]["code_status"] == "inspected"
    assert (tmp_path/"survey-links.jsonl").is_file()
    assert (tmp_path/"evidence.html").is_file()
    cache(tmp_path, README+b"changed")
    [row] = e.refresh(tmp_path, lib)
    assert row["pins"] == [manual] and row["state"] == "stale"


def test_missing_codex_is_a_service_failure_not_bad_research(monkeypatch):
    from tools import repo_analyze as a
    def missing(*args, **kwargs):
        raise FileNotFoundError("missing")
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="Codex"):
        a.ask("Reviewer", {})


def test_native_blocking_worker_processes_commit_without_status_or_polling(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows notification integration")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from tools import repo_watch as w
    lib = make(tmp_path, cached=False)
    waiting, reviewed = Event(), Event()
    with w.Notifications(tmp_path) as native, ThreadPoolExecutor(max_workers=1) as pool:
        class Events:
            def wait(self, timeout):
                assert timeout == w.INFINITE
                waiting.set()
                assert native.wait(8000)
                return True
        def finished(root, library):
            reviewed.set()
        result = pool.submit(w.consume, tmp_path, lib, Events(), fake, refresh=finished)
        try:
            assert waiting.wait(5)
            cache(tmp_path, README)
            assert reviewed.wait(5)
        finally:
            (tmp_path/"STOP_ANALYSIS").touch()
        assert result.result(timeout=5) == "stopped"
    assert not (tmp_path/"status.json").exists()
    assert len(list((tmp_path/"reviews").glob("*.jsonl"))) == 1


def test_recheck_a_cache_after_failure_without_rebilling_on_map_error(tmp_path):
    from tools import repo_watch as w
    lib = make(tmp_path)
    calls = []
    def refresh(*args):
        raise OSError("locked map")
    def dispatch(role, payload):
        calls.append(role)
        return fake(role, payload)
    assert w.consume(tmp_path, lib, None, dispatch, once=True, refresh=refresh) == "batch"
    info = json.loads((tmp_path/"analysis"/"state.json").read_text("utf8"))
    assert info["completed"] == 1 and info["map_error"] == "OSError"
    w.consume(tmp_path, lib, None, dispatch, once=True)
    assert calls == ["Researcher", "Reviewer"]


def test_snapshot_failure_recovers_without_another_notification(tmp_path, monkeypatch):
    from tools import repo_watch as w
    lib = make(tmp_path)
    real = w.analysis.pending
    events = []
    def flaky(*args, **kwargs):
        if not events:
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)
    class Events:
        def wait(self, timeout):
            events.append(timeout)
            if timeout == w.INFINITE:
                (tmp_path/"STOP_ANALYSIS").touch()
            return False
    monkeypatch.setattr(w.analysis, "pending", flaky)
    assert w.consume(tmp_path, lib, Events(), fake) == "stopped"
    assert len(events) == 2 and 0 < events[0] < 60000 and not real(tmp_path)


def test_snapshot_failure_becomes_visible_after_bounded_retries(tmp_path, monkeypatch):
    from tools import repo_watch as w
    lib = make(tmp_path)
    def broken(*args, **kwargs):
        raise PermissionError("locked")
    class Events:
        def wait(self, timeout):
            assert 0 < timeout < 60000
            return False
    monkeypatch.setattr(w.analysis, "pending", broken)
    assert w.consume(tmp_path, lib, Events(), fake) == "paused"
    info = json.loads((tmp_path/"analysis"/"state.json").read_text("utf8"))
    assert info["phase"] == "paused" and info["snapshot_error"] == "PermissionError"
    assert info["pending"] is None and (tmp_path/"STOP_ANALYSIS").exists()


def test_batch_with_unresolved_failure_exits_nonzero(tmp_path, monkeypatch):
    import sys
    from tools import repo_watch as w
    lib = make(tmp_path)
    def bad(*args, **kwargs):
        raise RuntimeError("CLI exited")
    monkeypatch.setattr(w.analysis, "process", bad)
    monkeypatch.setattr(sys, "argv", ["watch", "run", "--once", "--root", str(tmp_path), "--library", str(lib)])
    with pytest.raises(SystemExit, match="state.json"):
        w.main()


def test_path_must_be_a_whole_relative_filename_not_a_suffix(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    cache(tmp_path, README.replace(b"src/", b"other/src/"))
    [item] = a.pending(tmp_path)
    result = a.process(tmp_path, lib, item, fake, lambda *_: pytest.fail("not a literal path"))
    assert result["code_status"] == "pending" and result["code_reason"] == "no_explicit_path"


def test_symbol_in_an_unrelated_comment_cannot_confirm_a_function(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    source = dict(commit=SHA, path="src/sampler.py", body="def unrelated(): pass\n# open_slot", license="MIT")
    def wrong(role, payload):
        result = fake(role, payload)
        if role == "Code Researcher":
            result["quote"] = "def unrelated"
        return result
    with pytest.raises(ValueError, match="symbol"):
        a.process(tmp_path, lib, item, wrong, lambda *_: source)
    assert not local_pins(tmp_path)


def test_retry_just_the_deferred_file_and_review_again_when_code_is_available(tmp_path):
    from tools import repo_analyze as a
    from tools import repo_watch as w
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    def limited(root, url, path):
        return a.fetch_source(root, url, path, lambda *_: (429, b""))
    first = a.process(tmp_path, lib, item, fake, limited)
    assert first["code_path"] == "src/sampler.py" and first["code_reason"] == "paused"
    assert not a.pending(tmp_path) and len(a.pending(tmp_path, include_code=True)) == 1
    (tmp_path/"analysis"/"PAUSE_CODE").unlink()
    (tmp_path/"analysis"/"last-network").touch()
    os.utime(tmp_path/"analysis"/"last-network", (0, 0))
    roles = []
    def dispatch(role, payload):
        roles.append(role)
        if role == "Reviewer":
            assert payload["commit"] == SHA and payload["path"] == first["code_path"]
        return fake(role, payload)
    def fetch(root, url, path):
        return dict(commit=SHA, path=path, body="def open_slot():\n    return 1", license="MIT")
    assert w.consume(tmp_path, lib, None, dispatch, once=True, fetch=fetch) == "batch"
    assert roles == ["Code Researcher", "Reviewer"]
    assert not a.pending(tmp_path, include_code=True) and len(local_pins(tmp_path)) == 1
    assert len(list((tmp_path/"reviews").glob("*.jsonl"))) == 2


def test_code_backoff_never_delays_readme_review(tmp_path):
    from tools import repo_analyze as a
    from tools import repo_watch as w
    lib = make(tmp_path)
    (tmp_path/"analysis").mkdir()
    (tmp_path/"analysis"/"last-network").touch()
    [item] = a.pending(tmp_path)
    def no_request(root, url, path):
        return a.fetch_source(root, url, path, lambda *_: pytest.fail("cooldown"))
    result = a.process(tmp_path, lib, item, fake, no_request)
    assert result["code_reason"] == "cooldown" and not a.pending(tmp_path)
    class Events:
        def wait(self, timeout):
            assert 0 < timeout <= 90000
            (tmp_path/"STOP_ANALYSIS").touch()
            return True
    assert w.consume(tmp_path, lib, Events(), fake, fetch=no_request) == "stopped"
    info = json.loads((tmp_path/"analysis"/"state.json").read_text("utf8"))
    assert info["code_waiting"] == 1 and info["pending"] == 0


def test_rejection_keeps_reason_and_citations_separate_from_published_reviews(tmp_path):
    from tools import repo_analyze as a
    lib = make(tmp_path)
    [item] = a.pending(tmp_path)
    def reject(role, payload):
        if role == "Reviewer":
            return dict(approved=False, reason="Статья не подтверждает вывод о коде.")
        return fake(role, payload)
    def fetch(root, url, path):
        return dict(commit=SHA, path=path, body="def open_slot():\n    return 1", license="MIT")
    with pytest.raises(ValueError, match="rejected"):
        a.process(tmp_path, lib, item, reject, fetch)
    def empty(role, payload):
        if role == "Reviewer":
            return dict(approved=True, reason="  ")
        return fake(role, payload)
    with pytest.raises(ValueError, match="rejected"):
        a.process(tmp_path, lib, item, empty, fetch)
    entry, blank = (tmp_path/"analysis"/"rejections.jsonl").read_text("utf8").splitlines()
    assert json.loads(blank)["reason"] == "Missing reviewer explanation"
    record = json.loads(entry)
    assert record["reason"] == "Статья не подтверждает вывод о коде."
    assert record["digest"] == item["digest"] and record["lines"] == "2"
    assert record["code"] == URL+"/blob/"+SHA+"/src/sampler.py#L1"
    assert not list((tmp_path/"reviews").glob("*.jsonl")) and a.pending(tmp_path)
    a.process(tmp_path, lib, item, fake, fetch)
    assert (tmp_path/"analysis"/"rejections.jsonl").read_text("utf8").splitlines() == [entry, blank]
