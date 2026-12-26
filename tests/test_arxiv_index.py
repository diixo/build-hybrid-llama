"""Offline checks for the local PDF index. No PDF engine or network needed."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tools import arxiv_index as index


class IndexTests(unittest.TestCase):
    def test_page_links_preserve_annotation_only_and_wrapped_addresses(self):
        refs = index.links(
            "Code: https://github.com/Authors/\nmodel.git/tree/main and github.com/shared/lib.",
            ["https://github.com/authors/model/blob/aa/module.py",
             "https://gitlab.com/group/project", "https://notgithub.com/fake/project"],
        )
        self.assertEqual({(url.lower(), source) for url, source in refs}, {
            ("https://github.com/authors/model", "annotation"),
            ("https://github.com/authors/model", "text"),
            ("https://gitlab.com/group/project", "annotation"),
            ("https://github.com/shared/lib", "text"),
        })

    def test_does_not_create_links_from_lookalikes_or_half_a_url(self):
        self.assertFalse(index.links(
            "notgithub.com/foo/bar github.com/no-project https://example.com/github.com/a/b",
            ["file:///github.com/foo/bar", "https://github.com/user", "javascript:github.com/foo/bar"],
        ))

    def test_missing_and_explicit_fallback_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp)
            old = pdf / "2406.00001v1.pdf"
            old.write_bytes(b"local")
            self.assertIsNone(index.resolve(pdf, "2406.00001v3", {}))
            approved = {"2406.00001": "2406.00001v1"}
            self.assertEqual(index.resolve(pdf, "2406.00001v3", approved), old)
            exact = pdf / "2406.00001v3.pdf"
            exact.write_bytes(b"local")
            self.assertEqual(index.resolve(pdf, "2406.00001v3", approved), exact)

    def test_version_conflict_is_reported(self):
        with self.assertRaisesRegex(ValueError, "version"):
            index.validate_stamp("2406.00001v2", "arXiv:2406.00001v1 [cs.LG]")

    def test_reindex_removes_old_pages_and_links(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        index.schema(db)
        v = "2406.00001v1"
        index.replace(db, v, (10, 11), [("sample", []), ("masked language", [
            ("https://github.com/owner/project", "annotation")])])
        self.assertEqual(db.execute(
            "SELECT page FROM pages WHERE pages MATCH 'masked'").fetchall(), [(2,)])
        self.assertEqual(db.execute("SELECT page FROM mentions").fetchone(), (2,))
        index.replace(db, v, (11, 12), [("replacement", [])])
        self.assertEqual(db.execute("SELECT count(*) FROM mentions").fetchone(), (0,))
        self.assertEqual(db.execute("SELECT count(*) FROM pages").fetchone(), (1,))
        self.assertEqual(db.execute("SELECT body FROM pages").fetchone(), ("replacement",))
