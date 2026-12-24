"""Failure cases discovered by comparing outputs through different entry points."""
from pathlib import Path
import tempfile
import unittest

from docx import Document
from typer.testing import CliRunner

from src.cli import app
from src.detector import AcademicAIDetector
from src.evaluation import _rewritten, claim_changes
from src.handlers.base import body_blocks
from src.handlers.docx_handler import DocxHandler
from src.handlers.text_handler import TextHandler
from src.humanizer import AcademicHumanizer


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.detector = AcademicAIDetector()
        self.editor = AcademicHumanizer(self.detector)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_no_identifier_substitution(self):
        for token in ("#utilize", "%utilize%", "+utilize", "app::utilize", "utilize::test",
                      "utilize (arg)", "utilize\t(arg)", "@utilize", "utilize.json"):
            with self.subTest(token=token):
                text = f"We utilize the label {token} inside this text."
                self.assertEqual(self.editor.humanize(text), text.replace("We utilize", "We use"))

    def test_unicode_lookalikes_do_not_raise_or_change(self):
        for word in ("utılıze", "utiliſe", "utİlize"):
            source = f"We {word} a second recording in order to check the level."
            self.assertEqual(self.editor.humanize(source), source.replace("in order to", "to"))

    def test_mixed_fences_and_headings_follow_one_state_machine(self):
        blocks = ["~~~~python", "References", "~~~", "We utilize a key.", "~~~~", "Appendix B",
                  "We utilize our notes.", "References", "~~~", "Appendix C", "~~~", "Do not edit."]
        actual = [ok for _, ok in body_blocks((s, True) for s in blocks)]
        self.assertEqual([i for i, keep in enumerate(actual) if keep], [6])

    def test_plain_text_and_evaluator_protect_same_sections(self):
        for nl in ("\n", "\r\n", "\r"):
            for token in ("~~~", chr(96) * 3):
                with self.subTest(nl=nl, token=token):
                    source = nl.join(["We utilize a sensor.", token + "text", "", "We utilize this example.",
                                      "References", token, "We utilize a lens.", "References",
                                      "We utilize this title.", "Appendix A", "We utilize a filter.", ""])
                    expected = source
                    for key in ("sensor", "lens", "filter"):
                        expected = expected.replace("utilize a " + key, "use a " + key)
                    before, after = self.root / "a.txt", self.root / "b.txt"
                    before.write_bytes(source.encode("utf-8-sig"))
                    TextHandler(self.detector).process_document(before, after)
                    self.assertEqual(after.read_bytes(), expected.encode("utf-8-sig"))
                    self.assertEqual(_rewritten(source, self.editor), expected)

    def test_fenced_word_paragraphs_across_worker_counts(self):
        before = self.root / "a.docx"
        doc = Document()
        for text in ("~~~", "We utilize a variable.", "~~~", "We utilize our data."):
            doc.add_paragraph(text)
        doc.save(before)
        for workers in (1, 4):
            after = self.root / f"{workers}.docx"
            handler = DocxHandler(max_workers=workers)
            handler.process_document(before, after)
            self.assertEqual(handler.extract_blocks(after),
                             ["~~~", "We utilize a variable.", "~~~", "We use our data."])

    def test_swapped_values_and_reversed_claims(self):
        changes = claim_changes("The bus may leave early. Delay fell from 8 to 2 [1] [2].",
                                "The bus did not leave late. Delay fell from 2 to 8 [2] [1].")
        self.assertEqual(set(changes), {"negation", "uncertainty", "direction",
                                        "numbers_order", "citations_order"})
        self.assertFalse(claim_changes("We could not utilize 24 cases.", "We could not use 24 cases."))

    def test_compare_reads_without_writing_and_checks_all_blocks(self):
        a, b = self.root / "a.txt", self.root / "b.txt"
        original = "The bus left early.\nReferences\n[4] Study."
        revision = "The bus left late.\nReferences\n[5] Study."
        a.write_text(original)
        b.write_text(revision)
        result = CliRunner().invoke(app, ["compare", str(a), str(b), "--neural"])
        self.assertEqual(result.exit_code, 0, result.exception)
        for label in ("Review direction", "Review citations", "Insufficient"):
            self.assertIn(label, result.output)
        self.assertEqual((a.read_text(), b.read_text()), (original, revision))

    def test_compare_rejects_an_empty_draft(self):
        a, b = self.root / "a.txt", self.root / "b.txt"
        a.write_text("Testing.")
        b.write_text("")
        result = CliRunner().invoke(app, ["compare", str(a), str(b)])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("OCR", result.output)
