import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools import arxiv_index as index
from tools import arxiv_search as search


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        index.schema(self.db)
        self.v = "2406.00001v1"
        self.repo = "https://github.com/Example/Code"
        self.pin = self.repo + "/blob/" + "a" * 40 + "/model.py#L80"
        index.replace(self.db, self.v, (1, 2), [
            ("Intro with unrelated linked project", [(self.repo.lower(), "annotation")]),
            ("A masked diffusion example", [("https://github.com/test/library", "text")]),
        ])

    def test_query_returns_page_and_context_and_handles_operator_text(self):
        hits = list(search.hits(self.db, ["masked diffusion"]))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][:2], (self.v, 2))
        self.assertIn("example", hits[0][2])
        self.assertFalse(list(search.hits(self.db, ['example" OR "intro'])))
        self.assertFalse(list(search.hits(self.db, ["masked", "intro"])))

    def test_link_from_another_page_combines_with_curated_code_by_url(self):
        verified = {"repo": self.repo, "version": self.v, "code": self.pin,
                    "readme": self.repo + "/blob/main/README.md", "symbol": "loss"}
        projects = search.related(self.db, self.v, [verified], [self.repo], {})
        self.assertEqual(len(projects), 2)
        first, other = projects
        self.assertEqual(first["status"], "reviewed")
        self.assertIn(self.pin, first["code"])
        self.assertEqual(first["pdf"], {"annotation": [1]})
        self.assertEqual(other["status"], "candidate")
        self.assertEqual(other["pdf"], {"text": [2]})

    def test_catalog_does_not_promote_dependency_or_another_revision(self):
        archived = {"repo": self.repo, "version": "2406.00001v2", "code": self.pin}
        known = {self.repo.lower(): {"tree_sha": "c" * 40, "paths": ["model.py"]}}
        projects = search.related(self.db, self.v, [archived], [], known)
        self.assertEqual(len(projects), 2)
        self.assertTrue(all(p["status"] == "candidate" for p in projects))
        self.assertTrue(all(not p["code"] for p in projects))

    def test_original_pin_and_metadata_preserved_without_pdf_link(self):
        project = "https://github.com/new/repo"
        verified = {"repo": project, "version": self.v, "evidence": ["README"]}
        known = {project.lower(): {"tree_sha": "b" * 40, "paths": ["run.py"]}}
        projects = search.related(self.db, self.v, [verified], [project.lower()], known)
        self.assertEqual(projects[0]["status"], "catalog")
        self.assertEqual(projects[0]["code"], [project + "/blob/" + "b" * 40 + "/run.py"])
        self.assertTrue(projects[0]["metadata"])
        self.assertFalse(projects[0]["pdf"])

    def test_duplicate_file_links_prefer_a_line_anchor(self):
        meta = {"repo": self.repo, "version": self.v, "code": self.pin}
        known = {self.repo.lower(): {"tree_sha": "a" * 40, "paths": ["model.py"]}}
        projects = search.related(self.db, self.v, [meta], [], known)
        self.assertEqual(projects[0]["code"], [self.pin])


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = self.root = Path(folder.name)
        self.args = ["--research", str(root), "--library", str(root)]
        (root / "pdf").mkdir()
        self.pin = "https://github.com/team/paper/blob/" + "a" * 40 + "/loss.py#L3"
        self.repo = "https://github.com/team/paper"
        self.id = "2406.00002"
        self.v = self.id + "v1"
        other = "2406.00001"
        rows = {
            "arxiv_index": [{"id": i, "version": i + version, "title": "Paper " + i}
                            for i, version in [(other, "v3"), (self.id, "v1")]],
            "reading_notes": [{"id": self.id, "question": "Check loss", "target": "M3"}],
            "repositories": [{"url": "https://github.com/lab/tool", "role": "tool",
                              "readme": "README", "task": ["S00"]}],
            "paper_to_code": [],
            "pdf_code_refs": [{"id": self.id, "version": self.v, "repo": self.repo,
                               "readme": "README", "code": self.pin, "symbol": "loss"}],
            "github_candidates": [{"id": other, "repository": "https://github.com/unrelated/x"}],
        }
        for name, records in rows.items():
            (root / (name + ".jsonl")).write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        db = sqlite3.connect(root / index.DB_NAME)
        self.addCleanup(db.close)
        index.schema(db)
        with db:
            for v in [other + "v1", self.v]:
                pdf = root / "pdf" / (v + ".pdf")
                pdf.write_bytes(b"local")
                index.replace(db, v, index.fingerprint(pdf), [
                    ("preface", [(self.repo, "annotation")]), ("weighted loss", [])])

    def query(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(search.main(self.args + ["--jsonl", *args]), 0)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_full_text_joins_filtered_paper_to_a_pinned_function(self):
        row, = self.query("weighted loss", "--target", "m3", "--core")
        self.assertEqual((row["version"], row["page"]), (self.v, 2))
        self.assertEqual(row["repositories"][0]["code"], [self.pin])

    def test_reverse_search_prioritizes_reviewed_paper_over_a_citation(self):
        row, = self.query("--repo", "team/paper", "--limit", "1")
        self.assertEqual(row["version"], self.v)

    def test_standalone_project_and_reading_note_are_searchable(self):
        self.assertEqual(len(self.query("--projects")), 2)
        row, = self.query("--projects", "--target", "M3")
        self.assertEqual(row["versions"], [self.v])
        self.assertEqual(row["code"], [self.pin])

    def test_export_keeps_actual_revision_and_does_not_reuse_later_metadata(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(search.main(self.args + ["--export"]), 0)
        exported = (self.root / "pdf_repositories.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual(len(exported), 2)
        archived, = [r for r in map(json.loads, exported) if r["archived"]]
        self.assertEqual(archived["version"], "2406.00001v1")
        self.assertEqual(archived["catalog_version"], "2406.00001v3")
        self.assertEqual(len(archived["repositories"]), 1)
        self.assertEqual(archived["repositories"][0]["status"], "candidate")
