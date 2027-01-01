"""Run with python -m unittest -v test_citation_checker. No keys or PDFs needed."""

import json
import unittest
from types import SimpleNamespace

from citation_checker import check_citations, prepare_evidence, preview_index, source_previews


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"source": "OS.pdf", "page": 5, "content": "A deadlock involves a cycle."},
            {"source": "OS.pdf", "page": "5", "content": "Processes can wait indefinitely."},
            {"source": "DBMS.pdf", "page": 8, "content": "A rollback undoes changes."},
        ]
        self.passages = prepare_evidence(json.dumps(self.rows))

    def check(self, text):
        return check_citations(text, self.passages)

    def test_repeated_citation_groups_the_retrieved_passages(self):
        result = self.check("A [OS.pdf, Page 5]. B [OS.pdf, Page 5].")
        self.assertEqual(len(result["matched"]), 1)
        self.assertEqual(len(result["matched"][0]["passages"]), 2)
        self.assertFalse(result["invalid"])

    def test_page_must_belong_to_the_same_file(self):
        result = self.check("[OS.pdf, Page 8] [Missing.pdf, Page 5]")
        self.assertEqual(result["matched"], [])
        self.assertEqual(len(result["invalid"]), 2)

    def test_mixed_valid_and_invalid(self):
        result = self.check("[OS.pdf, Page 5] [DBMS.pdf, Page 8] [OS.pdf, Page 9]")
        self.assertEqual([r["source"] for r in result["matched"]], ["OS.pdf", "DBMS.pdf"])
        self.assertEqual(result["invalid"], ["[OS.pdf, Page 9]"])

    def test_no_history_or_context_leak(self):
        self.assertIsNone(check_citations("Hello", []))
        self.assertIsNone(check_citations("[paper.pdf](https://example.org)", []))
        result = check_citations("[OS.pdf, Page 5]", [])
        self.assertEqual(result["invalid"], ["[OS.pdf, Page 5]"])

    def test_no_citation_has_no_matches(self):
        self.assertEqual(self.check("I need more evidence."), {"matched": [], "invalid": []})

    def test_malformed_data_cannot_validate_references(self):
        for data in ["broken JSON", "{}", None, [None], [{"source": "OS.pdf", "page": 0}]]:
            self.assertEqual(prepare_evidence(data), [])
        bad = self.check("[OS.pdf, Page 0] [OS.pdf, Page 5-7] [OS, Page 5]")
        self.assertFalse(bad["matched"])
        self.assertEqual(len(bad["invalid"]), 3)

    def test_special_filename_and_text_blocks(self):
        data = [{"source": "Notes [2], বাংলা.pdf", "page": 2, "content": "Example"}]
        passages = prepare_evidence(data)
        result = check_citations([{"text": passages[0]["citation"]}], passages)
        self.assertEqual(result["matched"][0]["source"], data[0]["source"])

    def test_overlapping_chunks_are_joined_in_page_order(self):
        pieces = [(6, "orders online"), (0, "Place orders")]
        self.assertEqual(self.preview_for(pieces), ["Place orders online"])

    def test_preview_keeps_unrelated_or_conflicting_text_separate(self):
        for offset in (3, 30, None):
            with self.subTest(offset=offset):
                self.assertEqual(
                    self.preview_for([(0, "First line"), (offset, "Second line")]),
                    ["First line", "Second line"],
                )

    def preview_for(self, pieces):
        chunks = [
            SimpleNamespace(
                page_content=text,
                metadata={"source": "OS.pdf", "page": 5, "start_index": offset},
            )
            for offset, text in pieces
        ]
        rows = [dict(c.metadata, content=c.page_content) for c in chunks]
        result = check_citations("[OS.pdf, Page 5]", prepare_evidence(rows))
        return source_previews(result["matched"][0], preview_index({"chunks": chunks}))

    def test_preview_uses_only_original_text(self):
        reference = self.check("[OS.pdf, Page 5]")["matched"][0]

        def index(text):
            chunk = SimpleNamespace(page_content=text, metadata={"source": "OS.pdf", "page": 5})
            return preview_index({"chunks": [chunk]})

        original = self.rows[0]["content"]
        self.assertEqual(source_previews(reference, index(original)), [original, None])
        self.assertEqual(source_previews(reference, index("Different file")), [None, None])
        self.assertEqual(source_previews(reference, preview_index(None)), [None, None])


if __name__ == "__main__":
    unittest.main()
