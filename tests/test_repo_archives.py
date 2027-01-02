"""Offline checks for the isolated archive collection."""
from hashlib import sha256
import http.client
import io
import json
from pathlib import Path
import stat
import zipfile

import pytest

from tools import repo_archives as ar


A = "https://github.com/alpha/diffusion"
B = "https://github.com/beta/diffusion"
REV = "a"*40


@pytest.fixture(autouse=True)
def disk_budget(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(ar.shutil, "disk_usage", lambda p: SimpleNamespace(free=2*ar.RESERVE))


def bundle(entries=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.comment = REV.encode()
        z.writestr("repo-main/", b"")
        for path, data in entries or [("README.md", b"readme")]:
            z.writestr(path if isinstance(path, zipfile.ZipInfo) else "repo-main/"+path, data)
    return buffer.getvalue()


def listing(path, urls):
    path.mkdir(exist_ok=True)
    (path/"all-repositories.txt").write_text("\n".join(urls), encoding="utf8")
    (path/"repository-zip-links.txt").write_text("\n".join(ar.archive_url(u) for u in urls), encoding="utf8")
    return ar.plan(path)


def test_hosts_and_source_links_are_matched_before_any_download(tmp_path):
    gitlab = "https://gitlab.com/alpha/diffusion"
    gitee = "https://gitee.com/ascend/MindSpeed-MM"
    jobs = listing(tmp_path, [A, B, gitlab, gitee])
    assert len({j.folder.casefold() for j in jobs}) == 4
    assert ar.archive_url(A) == A+"/archive/HEAD.zip"
    assert ar.archive_url(gitlab) == "https://gitlab.com/api/v4/projects/alpha%2Fdiffusion/repository/archive.zip"
    assert ar.archive_url(gitee) == gitee+"/repository/archive/master.zip"
    listing(tmp_path, [A,B])
    (tmp_path/"repository-zip-links.txt").write_text(ar.archive_url(B)+"\n"+ar.archive_url(A))
    with pytest.raises(ValueError):
        ar.plan(tmp_path)
    with pytest.raises(ValueError):
        listing(tmp_path, [A,A.replace("alpha","Alpha")])
    for bad in (A+"/../x", A+"?ref=main", A+"/", "https://localhost/owner/repo",
                "https://github.com/alpha/..", "https://github.com/alpha/con.txt"):
        with pytest.raises(ValueError):
            ar.archive_url(bad)


def test_archive_redirect_hosts():
    ar.check_redirect(A, "https://codeload.github.com/alpha/diffusion/zip/"+REV)
    for bad in ("http://github.com/b/b", "https://github.com:1234/a/b", "https://github.com@other.org/",
                "https://gitlab.com/a/b", "https://codeload.github.com.example.org/"):
        with pytest.raises(ValueError):
            ar.check_redirect(A, bad)


def test_same_archive_and_repo_names_have_independent_verified_trees(tmp_path):
    jobs = listing(tmp_path, [A,B])
    for j in jobs:
        raw = bundle([("README.md",j.url.encode()), ("lib/run.py",b"pass")])
        path = tmp_path/"same.zip"
        path.write_bytes(raw)
        m = ar.unpack(j, tmp_path, path, j.link)
        assert m["url"]==j.url and m["revision"]==REV and m["files"]==2
        assert m["zip_sha256"]==sha256(raw).hexdigest()
        assert json.loads((tmp_path/j.folder/"source.json").read_bytes()) == m
        assert (tmp_path/j.folder/"src/lib/run.py").read_bytes()==b"pass"
    assert (tmp_path/"github.com/alpha/diffusion/src/README.md").read_text()==A
    assert (tmp_path/"github.com/beta/diffusion/src/README.md").read_text()==B
    with pytest.raises(FileExistsError):
        ar.unpack(jobs[0], tmp_path, path, jobs[0].link)
    assert ar.verify(jobs[0], tmp_path)["revision"] == REV
    (tmp_path/jobs[0].folder/"src/README.md").write_text(B)
    with pytest.raises(ValueError):
        ar.verify(jobs[0], tmp_path)


@pytest.mark.parametrize("member", ["../out", "safe/../out", "D:/out", "file:stream", r"..\outside",
                                     ".git/config", "/evil", "a//file"])
def test_zip_cannot_escape_or_publish_partial_checkout(tmp_path, member):
    job, = listing(tmp_path, [A])
    z = tmp_path/"untrusted.zip"
    z.write_bytes(bundle([("ok",b"ok"),(member,b"bad")]))
    with pytest.raises(ValueError):
        ar.unpack(job, tmp_path, z, job.link)
    assert not (tmp_path/job.folder).exists() and not (tmp_path/"out").exists()


def test_windows_case_collision_and_links_preserve_both_payloads_as_data(tmp_path):
    job, = listing(tmp_path, [A])
    z = tmp_path/"source.zip"
    symlink = zipfile.ZipInfo("repo-main/link")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777)<<16
    z.write_bytes(bundle([("lib/X",b"upper"),("lib/x",b"lower"),("aux.txt",b"text"),
                          (symlink,b"../../outside")]))
    m = ar.unpack(job, tmp_path, z, job.link)
    tree = tmp_path/job.folder/"src"
    assert len(m["renamed"]) >= 2
    assert m["links_as_text"] == ["link"]
    assert not (tree/"link").is_symlink()
    assert {p.read_bytes() for p in tree.rglob("*") if p.is_file()} == {
        b"upper", b"lower", b"text", b"../../outside"}


def test_mismatched_commit_or_bad_crc_is_never_published(tmp_path):
    job, = listing(tmp_path, [A])
    z = tmp_path/"source.zip"
    z.write_bytes(bundle())
    with pytest.raises(ValueError):
        ar.unpack(job, tmp_path, z, "https://codeload.github.com/alpha/diffusion/zip/"+"b"*40)
    z.write_bytes(bundle().replace(b"readme", b"BROKEN"))
    with pytest.raises(zipfile.BadZipFile):
        ar.unpack(job, tmp_path, z, job.link)
    assert not (tmp_path/job.folder).exists()


def fake_fetch(job, path, root, reserve):
    path.write_bytes(bundle([("README.md",job.url.encode())]))
    return job.link


def test_resume_after_stop_retains_source_and_matches_the_index(tmp_path):
    root = tmp_path/"out"
    listing(tmp_path, [A,B])
    def stop(job, path, root, reserve):
        (root/"STOP").touch()
        return fake_fetch(job, path, root, reserve)
    r = ar.run(tmp_path, root, fetch=stop, interval=0)
    assert r["phase"]=="stopped" and r["counts"]=={"pending":2}
    r = ar.run(tmp_path, root, resume=True, limit=1, fetch=fake_fetch, interval=0)
    assert r["counts"]=={"archived":1,"pending":1} and not (root/"github.com").exists()
    calls = []
    def next_job(job, path, root, reserve):
        calls.append(job.url)
        return fake_fetch(job, path, root, reserve)
    assert ar.run(tmp_path, root, fetch=next_job, interval=0)["counts"]=={"ready":2}
    assert calls == [B]
    assert ar.run(tmp_path, root, fetch=next_job, interval=0)["phase"]=="done"
    assert calls == [B]
    text = (root/"index.tsv").read_text(encoding="utf-8-sig")
    assert A in text and B in text and text.count(REV)==2
    assert len(list(root.rglob("*.zip"))) == 2 and "zip_path" in text
    (root/"github.com/alpha/diffusion/src/README.md").write_text("edited")
    r = ar.run(tmp_path, root, fetch=next_job, interval=0)
    assert calls==[B] and r["counts"]=={"ready":1,"failed":1}
    assert r["archived"] == 2 and r["extracted"] == 1
    assert (root/"index.tsv").read_text(encoding="utf-8-sig").count("\tverified\t") == 2


def test_low_space_and_partial_download_do_not_consume_a_job(tmp_path, monkeypatch):
    root = tmp_path/"out"
    listing(tmp_path, [A])
    calls = []
    def fill(job, path, root, reserve):
        calls.append(job.url)
        return fake_fetch(job, path, root, reserve)
    with monkeypatch.context() as patch:
        from types import SimpleNamespace
        patch.setattr(ar.shutil, "disk_usage", lambda p: SimpleNamespace(free=1000))
        assert ar.run(tmp_path,root,fetch=fill,interval=0,reserve=1001)["phase"]=="low_space"
        assert calls==[]
        assert ar.run(tmp_path,root,fetch=fill,interval=0,reserve=500)["phase"]=="low_space"
        assert calls==[A] and not (root/"github.com/alpha/diffusion").exists()
    assert ar.run(tmp_path,root,fetch=fill,interval=0)["counts"]=={"ready":1}


def test_unavailable_and_invalid_cached_results_are_not_successes(tmp_path):
    root = tmp_path/"out"
    listing(tmp_path, [A,B])
    def malformed(job, path, root, reserve):
        if job.url == A:
            raise ar.HTTPError(job.link,404,"missing",{},None)
        path.write_bytes(b"<html>login</html>")
        return job.link
    r = ar.run(tmp_path,root,fetch=malformed,interval=0)
    assert r["phase"]=="incomplete" and r["counts"]=={"failed":2}
    assert ar.run(tmp_path,root,fetch=fake_fetch,interval=0)["counts"]=={"failed":2}
    assert ar.run(tmp_path,root,fetch=fake_fetch,interval=0,retry=True)["counts"]=={"ready":2}


def test_throttle_deadline_survives_a_restart_and_does_not_block_other_jobs(tmp_path):
    root = tmp_path/"out"
    listing(tmp_path, [A,B])
    calls = []
    def limited(job, path, root, reserve):
        calls.append(job.url)
        raise ar.HTTPError(job.link,429,"later",{"Retry-After":"2200"},None)
    r = ar.run(tmp_path,root,fetch=limited,interval=0,limit=1)
    assert r["counts"]=={"pending":2}
    now = ar.time.time()
    assert json.loads((root/"state.json").read_bytes())["deadline"] > now+2100
    (root/"STOP").touch()
    assert ar.run(tmp_path,root,fetch=limited,interval=0)["phase"]=="stopped"
    assert calls==[A]


def test_streamed_download_checks_host_size_and_handles_incomplete_responses(tmp_path):
    job, = listing(tmp_path,[A])
    class Stream(io.BytesIO):
        status = 200
        headers = {"Content-Length":"100"}
        def geturl(self):
            return job.link
    with pytest.raises(http.client.HTTPException, match="length"):
        ar.receive(job,Stream(b"zip"),tmp_path/"test.zip",tmp_path,reserve=0)
    with pytest.raises(ar.SpaceError):
        ar.receive(job,Stream(b"zip"),tmp_path/"more.zip",tmp_path,reserve=10**18)


def test_space_for_small_projects_survives_one_oversized_zip(tmp_path):
    root = tmp_path/"out"
    listing(tmp_path,[A,B])
    def one_large(job,path,root,reserve):
        if job.url == A:
            raise ar.SpaceError("Project too large for current free space")
        return fake_fetch(job,path,root,reserve)
    r = ar.run(tmp_path,root,fetch=one_large,interval=0,reserve=0)
    assert r["phase"]=="low_space" and r["counts"]=={"waiting_space":1,"archived":1} and r["extracted"]==0
    assert ar.run(tmp_path,root,fetch=fake_fetch,interval=0,resume=True)["counts"]=={"ready":2}


def test_multiple_redirects_remain_bound_to_original_site():
    req = ar.Request("https://codeload.github.com/alpha/diffusion/zip/HEAD")
    handler = ar.Redirects(A)
    target = "https://codeload.github.com/alpha/diffusion/zip/"+REV
    assert handler.redirect_request(req,None,302,"",{},target).full_url==target
    with pytest.raises(ValueError):
        handler.redirect_request(req,None,302,"",{},"https://example.com/test")


def test_early_stop_and_recovery_of_unindexed_directory(tmp_path):
    root = tmp_path/"out"
    root.mkdir()
    job, = listing(tmp_path,[A])
    source = tmp_path/"repo.zip"
    source.write_bytes(bundle())
    ar.unpack(job,root,source,job.link)
    def pinned(job, path, root, reserve):
        assert job.link == A+"/archive/"+REV+".zip"
        path.write_bytes(source.read_bytes())
        return job.link
    before = (root/job.folder/"source.json").read_bytes()
    assert ar.run(tmp_path,root,fetch=pinned)["phase"]=="done"
    assert (root/job.folder/"source.json").read_bytes() == before
    def never(*args):
        pytest.fail("Already downloaded")
    (root/"STOP").touch()
    assert ar.run(tmp_path,root,fetch=never)["phase"]=="stopped"


def test_existing_project_folder_without_a_receipt_is_untouched(tmp_path):
    root = tmp_path/"out"
    job, = listing(tmp_path,[A])
    target = root/job.folder
    target.mkdir(parents=True)
    (target/"note.txt").write_bytes(b"mine")
    r = ar.run(tmp_path,root,fetch=lambda *args: pytest.fail("Existing target"))
    assert r["counts"]=={"failed":1}
    assert [p.name for p in target.iterdir()]==["note.txt"]


def test_stop_during_recheck_precedes_further_reads(tmp_path, monkeypatch):
    root = tmp_path/"out"
    listing(tmp_path, [A,B])
    assert ar.run(tmp_path, root, fetch=fake_fetch, interval=0)["phase"]=="done"
    checked = []
    original = ar.verify
    def check(job, root):
        checked.append(job.url)
        (root/"STOP").touch()
        return original(job, root)
    monkeypatch.setattr(ar, "verify", check)
    assert ar.run(tmp_path, root)["phase"]=="stopped"
    assert checked == [A]


@pytest.mark.parametrize("bad", ["type", "revision", "final"])
def test_bad_receipt_is_isolated_and_never_relabels_the_snapshot(tmp_path, bad):
    root = tmp_path/"out"
    root.mkdir()
    job, _ = listing(tmp_path, [A,B])
    path = tmp_path/"repo.zip"
    path.write_bytes(bundle())
    meta = ar.unpack(job, root, path, "https://codeload.github.com/alpha/diffusion/zip/"+REV)
    receipt = root/job.folder/"source.json"
    if bad == "type":
        meta = []
    elif bad == "revision":
        meta["revision"] = "b"*40
    else:
        meta["resolved_url"] = "https://example.org/shadow"
    receipt.write_text(json.dumps(meta), encoding="utf8")
    result = ar.run(tmp_path,root,fetch=fake_fetch,interval=0)
    assert result["counts"]=={"failed":1,"archived":1} and result["extracted"]==0
    assert json.loads(receipt.read_bytes()) == meta


def test_short_http_response_remains_retryable(tmp_path):
    class Partial(io.BytesIO):
        status = 200
        headers = {"Content-Length":"1024"}
        def geturl(self):
            return ar.archive_url(A)
    def cut(job, path, root, reserve):
        return ar.receive(job, Partial(b"only part"), path, root, reserve)
    root = tmp_path/"out"
    listing(tmp_path, [A])
    report = ar.run(tmp_path,root,fetch=cut,interval=0,limit=1)
    assert report["counts"]=={"pending":1}
    assert report["last"]["result"]=="retry"
    assert not (root/"github.com/alpha/diffusion").exists()


def test_publication_retries_a_transient_windows_lock_and_never_replaces(tmp_path, monkeypatch):
    job, = listing(tmp_path, [A])
    archive = tmp_path/"source.zip"
    archive.write_bytes(bundle())
    rename = Path.rename
    calls = []
    def held(src, dst):
        calls.append(src)
        if len(calls) == 1:
            raise PermissionError("temporary file lock")
        return rename(src, dst)
    monkeypatch.setattr(Path, "rename", held)
    monkeypatch.setattr(ar.time, "sleep", lambda delay: None)
    assert ar.unpack(job,tmp_path,archive,job.link)["files"] == 1
    assert len(calls)==2
    with pytest.raises(FileExistsError):
        ar.unpack(job,tmp_path,archive,job.link)
    assert len(calls)==2


def test_four_parallel_zips_before_any_unpack(tmp_path, monkeypatch):
    from threading import Barrier
    root = tmp_path/"out"
    urls = [f"https://github.com/team{i}/diffusion" for i in range(5)]
    jobs = listing(tmp_path, urls)
    barrier = Barrier(4, timeout=4)
    def parallel(job, path, root, reserve):
        if job.url != urls[-1]:
            barrier.wait()
        return fake_fetch(job, path, root, reserve)
    original = ar.unpack
    started = []
    def after_all(*args, **kwargs):
        assert all((root/"archives"/j.folder/"source.zip").is_file() for j in jobs)
        started.append(args[0].url)
        return original(*args, **kwargs)
    monkeypatch.setattr(ar, "unpack", after_all)
    r = ar.run(tmp_path, root, fetch=parallel, workers=4, interval=0)
    assert r["phase"] == "done" and r["archived"] == r["extracted"] == 5
    assert started == urls
    for j in jobs:
        package = root/"archives"/j.folder
        with zipfile.ZipFile(package/"source.zip") as z:
            assert z.read("repo-main/README.md").decode() == j.url
        assert json.loads((package/"archive.json").read_bytes())["url"] == j.url
        assert (root/j.folder/"src/README.md").read_text() == j.url


def test_one_404_blocks_every_extraction_until_recovered(tmp_path, monkeypatch):
    root = tmp_path/"out"
    jobs = listing(tmp_path, [A,B])
    calls = []
    def missing(job, path, root, reserve):
        calls.append(job.url)
        if job.url == A:
            raise ar.HTTPError(job.link, 404, "missing", {}, None)
        return fake_fetch(job, path, root, reserve)
    def forbidden(*args):
        pytest.fail("Even the extraction phase must wait for all ZIPs")
    with monkeypatch.context() as patch:
        patch.setattr(ar.Collection, "extract", forbidden)
        r = ar.run(tmp_path, root, fetch=missing, interval=0)
    assert r["counts"] == {"archived":1, "failed":1}
    assert r["extracted"] == 0 and r["phase"] == "incomplete"
    assert "HTTP 404" in (root/"index.tsv").read_text(encoding="utf-8-sig")
    assert (root/"archives"/jobs[1].folder/"source.zip").is_file()
    assert not (root/jobs[1].folder).exists()
    assert ar.run(tmp_path,root,fetch=missing,interval=0)["extracted"] == 0
    assert sorted(calls) == [A,B]
    assert ar.run(tmp_path,root,fetch=fake_fetch,interval=0,retry=True)["extracted"] == 2


def test_recheck_saved_zip_before_extraction_never_clobbers(tmp_path):
    root = tmp_path/"out"
    jobs = listing(tmp_path, [A,B])
    r = ar.run(tmp_path, root, fetch=fake_fetch, interval=0, limit=1)
    assert r["archived"] == 1 and r["extracted"] == 0
    path = root/"archives"/jobs[0].folder/"source.zip"
    edited = bundle([("README.md", b"edited")])
    path.write_bytes(edited)
    r = ar.run(tmp_path,root,fetch=fake_fetch,interval=0)
    assert r["counts"] == {"failed":1,"archived":1} and r["extracted"] == 0
    assert path.read_bytes() == edited


def test_refetch_rejects_head_drift_for_existing_tree(tmp_path):
    root = tmp_path/"out"
    root.mkdir()
    job, = listing(tmp_path, [A])
    path = tmp_path/"first.zip"
    path.write_bytes(bundle())
    meta = ar.unpack(job,root,path,job.link)
    def drift(job, path, root, reserve):
        assert job.link == A+"/archive/"+REV+".zip"
        path.write_bytes(bundle().replace(REV.encode(), b"b"*40))
        return job.link
    r = ar.run(tmp_path,root,fetch=drift,interval=0)
    assert r["archived"] == 0 and r["counts"] == {"failed":1}
    assert ar.verify(job, root) == meta


def test_sibling_success_cannot_cancel_global_cooldown(tmp_path):
    from threading import Barrier
    root = tmp_path/"out"
    listing(tmp_path, [A,B])
    pair = Barrier(2, timeout=4)
    def limited(job, path, root, reserve):
        pair.wait()
        if job.url == A:
            raise ar.HTTPError(job.link,429,"later",{"Retry-After":"2200"},None)
        return fake_fetch(job,path,root,reserve)
    r = ar.run(tmp_path,root,fetch=limited,workers=2,interval=0,limit=2)
    assert r["counts"] == {"archived":1,"pending":1}
    assert r["failures"] == 1 and r["extracted"] == 0
    assert json.loads((root/"state.json").read_bytes())["deadline"] > ar.time.time()+2100


@pytest.mark.parametrize("workers", [0,9])
def test_worker_limits(tmp_path, workers):
    listing(tmp_path, [A])
    with pytest.raises(ValueError):
        ar.run(tmp_path, tmp_path/"out", fetch=fake_fetch, workers=workers)


def test_archives_only_never_extracts_even_when_complete(tmp_path, monkeypatch):
    jobs = listing(tmp_path, [A,B])
    root = tmp_path/"out"
    def forbidden(*args, **kwargs):
        pytest.fail("Must not enter extraction stage in archives-only mode")
    with monkeypatch.context() as patch:
        patch.setattr(ar, "unpack", forbidden)
        for _ in range(2):
            result = ar.run(tmp_path,root,interval=0,fetch=fake_fetch,archives_only=True)
            assert result["phase"] == "archived" and result["archived"] == 2
            assert result["requests"] == 2 and result["extracted"] == 0
    assert all(not (root/job.folder).exists() for job in jobs)
    assert ar.run(tmp_path,root,fetch=forbidden)["phase"] == "done"


@pytest.mark.parametrize("archives_only", [False, True])
def test_lost_archive_during_last_download_blocks_all_new_extraction(tmp_path, archives_only):
    jobs = listing(tmp_path, [A,B])
    root = tmp_path/"out"
    def damaged(job, path, root, reserve):
        if job.url == B:
            (root/"archives"/jobs[0].folder/"source.zip").write_bytes(b"corrupted")
        return fake_fetch(job,path,root,reserve)
    result = ar.run(tmp_path,root,interval=0,workers=1,fetch=damaged,archives_only=archives_only)
    assert result["phase"] == "incomplete" and result["archived"] == 1
    assert not (root/"github.com").exists() and result["extracted"] == 0


def test_change_after_check_cannot_publish_different_payload(tmp_path, monkeypatch):
    jobs = listing(tmp_path, [A,B])
    root = tmp_path/"out"
    original = ar.unpack
    def changed(job, root, archive, final, **kwargs):
        if job.url == A:
            archive.write_bytes(bundle([("README.md", b"unrelated")]))
        return original(job, root, archive, final, **kwargs)
    monkeypatch.setattr(ar,"unpack",changed)
    result = ar.run(tmp_path,root,interval=0,fetch=fake_fetch)
    assert result["phase"] == "incomplete" and result["archived"] == 1
    assert all(not (root/job.folder).exists() for job in jobs)


def test_worker_never_spends_reserved_space_while_another_writes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace
    from tools import archive_store
    start = Barrier(2, timeout=4)
    paths = [tmp_path/"a",tmp_path/"b"]
    def free(root):
        used = sum(path.stat().st_size for path in paths if path.exists())
        return SimpleNamespace(free=ar.RESERVE+10-used)
    monkeypatch.setattr(ar.shutil,"disk_usage", free)
    def attempt(path):
        start.wait()
        try:
            return archive_store.transfer(io.BytesIO(b"payload"),path,tmp_path,ar.RESERVE)
        except ar.SpaceError:
            return 0
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(attempt, paths)) == [0,7]
    assert free(tmp_path).free == ar.RESERVE+3


def test_zip_members_use_the_same_file_handle_as_the_digest(tmp_path, monkeypatch):
    from tools import source_zip
    job, = listing(tmp_path, [A])
    path = tmp_path/"source.zip"
    path.write_bytes(bundle())
    original_hashes = source_zip.hashes
    original_zip = zipfile.ZipFile
    hashed = []
    def hashing(stream, *args, **kwargs):
        hashed.append(stream)
        return original_hashes(stream, *args, **kwargs)
    def opening(stream, *args, **kwargs):
        assert stream is hashed[0] and not stream.closed
        return original_zip(stream, *args, **kwargs)
    monkeypatch.setattr(source_zip, "hashes", hashing)
    monkeypatch.setattr(zipfile, "ZipFile", opening)
    assert ar.unpack(job,tmp_path,path,job.link)["files"] == 1
