"""Offline CLI integration, document integrity and portable neural inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from docx import Document
from typer.testing import CliRunner

from src.cli import app
from src.handlers.pdf_handler import fitz
from src.neural import AbstractScorer, WINDOW, default_scorer, tokenize, windows


TEXT = (
    "In order to compare the two queues, we replayed 48 traces [12]. "
    "We did not remove the first trace from either recording. "
    "The median delay fell from 17.4 ms to 12.8 ms. "
    "The fastest trace came from the first day, before the new policy took effect. "
    "We cannot attribute the difference to the policy alone."
)
EDIT = TEXT.replace("In order to", "To")


class NeuralTests(unittest.TestCase):
    def test_bundled_model_matches_repeat_runs(self):
        original = default_scorer().score(TEXT)
        self.assertIsNotNone(original)
        self.assertEqual(original, AbstractScorer().score(TEXT))
        self.assertEqual(original.windows, 1)
        for value in (original.combined, original.mlp, original.cnn):
            self.assertTrue(0 <= value <= 1)
        other = default_scorer().score("The model was tested against our data. " * 10)
        self.assertNotEqual((other.mlp, other.cnn), (original.mlp, original.cnn))

    def test_no_verdict_on_insufficient_input(self):
        for passage in ("", "test " * 49, "10.034 " * 80, "незнакомое " * 80):
            self.assertIsNone(default_scorer().score(passage))

    def test_token_normalization(self):
        self.assertEqual(tokenize("Paper’s ０.２%"), ["paper's", "<num>", "%"])

    def test_long_document_windows_do_not_drop_or_repeat_tokens(self):
        items = list(range(WINDOW * 2 + 1))
        parts = list(windows(items))
        self.assertEqual(sum(parts, []), items)
        self.assertLessEqual(max(map(len, parts)), WINDOW)
        self.assertGreater(min(map(len, parts)), WINDOW // 2)
        score = default_scorer().score(TEXT * 15)
        self.assertGreater(score.windows, 1)
        self.assertIn("experimental", score.assessment)

    def test_disagreement_abstains_even_at_extreme_scores(self):
        scorer = AbstractScorer()
        scorer.logits = lambda _: (50, -1)
        self.assertEqual(scorer.score(TEXT).assessment, "inconclusive")
        scorer.logits = lambda _: (-50, 1)
        self.assertEqual(scorer.score(TEXT).assessment, "inconclusive")


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = CliRunner()

    def command(self, *args, success=True):
        result = self.runner.invoke(app, list(map(str, args)), terminal_width=120)
        self.assertEqual(result.exit_code == 0, success, (result.output, result.exception))
        return result.output

    def test_word_preview_and_saved_output_agree(self):
        doc = Document()
        doc.add_paragraph(TEXT)
        doc.add_paragraph("References")
        doc.add_paragraph("In order to preserve this title, leave it unchanged.")
        source, target = self.root / "source.docx", self.root / "out.docx"
        doc.save(source)
        source_bytes = source.read_bytes()
        preview = self.command("scan", source, "--neural", "--suggestions")
        self.assertIn("TextCNN", preview)
        self.assertIn("1 suggested", preview)
        self.assertNotIn("preserve this title", preview)
        self.assertEqual(list(self.root.iterdir()), [source])
        output = self.command("humanize", source, "--neural", "-o", target)
        self.assertIn("Combined", output)
        self.assertEqual(source.read_bytes(), source_bytes)
        saved = Document(target).paragraphs
        self.assertEqual(saved[0].text, EDIT)
        self.assertEqual(saved[2].text, doc.paragraphs[2].text)
        self.assertNotIn("TextCNN", self.command("scan", target))

    def test_pdf_reopens_with_actual_edits(self):
        source, target = self.root / "paper.pdf", self.root / "out.pdf"
        with fitz.open() as pdf:
            page = pdf.new_page()
            self.assertGreater(page.insert_textbox((50, 70, 450, 500), TEXT, fontsize=12), 0)
            pdf.save(source)
        self.command("humanize", source, "-o", target, "--neural")
        with fitz.open(target) as pdf:
            self.assertEqual(" ".join(pdf[0].get_text().split()), EDIT)
        self.assertIn("TextCNN", self.command("scan", target, "--neural"))

    def test_blank_pdf_has_no_score(self):
        path = self.root / "blank.pdf"
        with fitz.open() as pdf:
            pdf.new_page()
            pdf.save(path)
        self.assertIn("Insufficient", self.command("scan", path, "--neural"))

    def test_text_preserves_bom_references_appendices_and_line_endings(self):
        path = self.root / "report.txt"
        content = TEXT + "\r\n \r\nReferences\r\n" + TEXT + "\r\nAppendix A\r\n\r\n" + TEXT + "\r\n"
        path.write_bytes(content.encode("utf-8-sig"))
        self.command("humanize", path, "--neural")
        expected = EDIT + "\r\n \r\nReferences\r\n" + TEXT + "\r\nAppendix A\r\n\r\n" + EDIT + "\r\n"
        self.assertEqual((self.root / "report_humanized.txt").read_bytes(), expected.encode("utf-8-sig"))
        self.assertEqual(path.read_bytes(), content.encode("utf-8-sig"))

    def test_invalid_paths_and_encoding(self):
        path = self.root / "report.txt"
        path.write_bytes(b"\xff")
        self.command("humanize", path, "-o", path, success=False)
        self.command("humanize", path, "-o", path.with_suffix(".pdf"), success=False)
        for cmd in ("scan", "humanize"):
            self.assertIn("UTF-8", self.command(cmd, path, success=False))
        self.assertFalse((self.root / "report_humanized.txt").exists())


if __name__ == "__main__":
    unittest.main()
