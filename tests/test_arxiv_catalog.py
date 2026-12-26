import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tools import arxiv_catalog as catalog
from tools import arxiv_index as index


class CatalogTests(unittest.TestCase):
    def test_excerpt_prefers_contribution_and_removes_pdf_hyphenation(self):
        body = ("Name, author. ABSTRACT Prior research is hard. "
                "We propose a new dis\x02crete diffusion model for text generation. "
                "1 Introduction We introduce a different method.")
        self.assertEqual(catalog.excerpt(body),
                         "We propose a new discrete diffusion model for text generation.")

    def test_uses_real_text_without_guessing_and_limits_length(self):
        self.assertEqual(catalog.excerpt("Contact authors here, no paper text"), "")
        self.assertEqual(catalog.excerpt("We introduce a small language model for testing."),
                         "We introduce a small language model for testing.")
        self.assertLessEqual(len(catalog.excerpt("Abstract " + "Method " * 120)), 280)

    def test_embedded_data_cannot_inject_markup_or_external_scripts(self):
        page = catalog.render([{"title": "</script><img src=x>", "version": "2406.07524v2"}])
        self.assertNotIn("<img", page)
        data = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
        self.assertEqual(json.loads(data[1])[0]["title"], "</script><img src=x>")
        self.assertNotRegex(page, r'(?:src|href)="https?://')

    def test_offline_catalog_and_agent_index_use_identical_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards = [{"title": "First", "file": "pdf/2406.07524v2.pdf"}, {"title": "Second"}]
            catalog.write_catalog(root, cards)
            data = (root / "briefs.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(list(map(json.loads, data)), cards)
            self.assertIn(cards[0]["file"], (root / "catalog.html").read_text(encoding="utf8"))

    def test_card_uses_physical_file_and_distinguishes_code_from_mentions(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "pdf").mkdir()
        name = "2406.07524v1"
        path = root / "pdf" / (name + ".pdf")
        path.write_bytes(b"offline")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        index.schema(db)
        index.replace(db, name, index.fingerprint(path), [
            ("Title only", []), ("Abstract We present a compact model for testing the catalog.", [])])
        paper = dict(id="2406.07524", version="2406.07524v2", title="Title", tags=["language"],
                     published="2024-06-12", first_author="Name", queue="language")
        item = catalog.card(db, root, paper, name, [{"repo": "https://github.com/user/lib",
                             "status": "candidate"}], [])
        self.assertEqual(item["version"], name)
        self.assertEqual(item["file"], "pdf/2406.07524v1.pdf")
        self.assertEqual(item["page"], 2)
        self.assertTrue(item["archived"])
        self.assertFalse(item["projects"])
        self.assertEqual(item["mentions"], ["user/lib"])
        path.write_bytes(b"changed PDF")
        with self.assertRaisesRegex(ValueError, "index"):
            catalog.card(db, root, paper, name, [], [])

    def test_project_uses_its_own_research_snapshot(self):
        root = Path(__file__).resolve().parents[1]
        research = root / "docs" / "gptr-diffusion" / "research"
        self.assertEqual(research, index.RESEARCH)
        self.assertEqual(len(index.papers(research, "all")), 5064)
        self.assertEqual(len(index.papers(research, "core")), 92)
        self.assertEqual(len(index.alternatives(index.RETRIES)), 18)
        plan = root / "todo" / "SDLC_GPTR_DIFFUSION.md"
        self.assertIn("compare_diffusion.py", plan.read_text(encoding="utf8"))
        for path in [plan, research / "ARXIV_SOURCES.md"]:
            md = path.read_text(encoding="utf8")
            self.assertFalse(re.search(r"\]\(https?://(?:export\.)?arxiv\.org/(?:pdf|abs|html)/", md), path)
        self.assertEqual(md.count(".pdf)"), 92)
