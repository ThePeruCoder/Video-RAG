import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document

from core import extractor
from utils.document_processor import process_document


class DocumentOrderTests(unittest.TestCase):
    def test_tables_follow_their_surrounding_paragraphs_and_headings(self):
        doc = Document()
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Preface"
        doc.add_heading("Plan", level=1)
        table = doc.add_table(rows=2, cols=2)
        for row, values in zip(table.rows, [("Task", "Owner"), ("Ship", "Ada")]):
            for cell, value in zip(row.cells, values):
                cell.text = value
        doc.add_paragraph("After table")
        doc.add_heading("Details", level=2)
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Friday"

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.docx"
            doc.save(path)
            page, = process_document(str(path))

        expected = [
            ("Preface", None, None),
            ("Plan", "Plan", 1),
            ("Task | Owner", "Plan", 1),
            ("Ship | Ada", "Plan", 1),
            ("After table", "Plan", 1),
            ("Details", "Details", 2),
            ("Friday", "Details", 2),
        ]
        self.assertEqual(page["content"], "\n".join(row[0] for row in expected))
        self.assertEqual(
            [(e["text"], e["section"], e["heading_level"]) for e in page["elements"]],
            expected,
        )


class ExtractionTests(unittest.TestCase):
    operations = [
        (extractor.extract_action_items, "No action items found."),
        (extractor.extract_key_decisions, "No key points found."),
        (extractor.extract_questions, "No open questions found."),
    ]

    def test_short_transcript_preserves_single_response(self):
        for extract, _ in self.operations:
            with self.subTest(extract=extract), patch.object(extractor, "build_chain") as build:
                chain = build.return_value
                chain.invoke.return_value = " 1. Original wording.\n"
                self.assertEqual(extract("Short transcript"), chain.invoke.return_value)
                chain.invoke.assert_called_once_with("Short transcript")

    def test_long_transcript_bounded_and_merged_in_order(self):
        transcript = "😀" * 24000
        for extract, empty in self.operations:
            with self.subTest(extract=extract), patch.object(extractor, "build_chain") as build:
                chain = build.return_value
                chain.invoke.side_effect = [
                    "1. Ship\n   Owner: Ada", empty, "1. Ship\n   Owner: Ada\n2. Review"
                ]
                result = extract(transcript)
                parts = [call.args[0] for call in chain.invoke.call_args_list]
                self.assertEqual("".join(parts), transcript)
                self.assertTrue(all(len(part.encode()) <= 32000 for part in parts))
                self.assertEqual(result, "1. Ship\n   Owner: Ada\n2. Review")

    def test_no_findings_reported_once(self):
        for extract, empty in self.operations:
            with self.subTest(extract=extract), patch.object(extractor, "build_chain") as build:
                chain = build.return_value
                chain.invoke.return_value = empty
                self.assertEqual(extract("Sentence. " * 4000), empty)
                self.assertGreater(chain.invoke.call_count, 1)
