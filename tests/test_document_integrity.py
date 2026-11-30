import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz
from docx import Document
from docx.oxml import OxmlElement

from src.detector import AcademicAIDetector
from src.handlers.docx_handler import DocxHandler
from src.handlers.pdf_handler import PDFHandler
from src.humanizer import HumanizationResult


class FixedRewriter:
    """Test document reconstruction independently of the candidate generator."""

    def __init__(self, replacements):
        self.detector = AcademicAIDetector()
        self.replacements = replacements

    def humanize_paragraph(self, source):
        target = self.replacements.get(source, source)
        return HumanizationResult(
            original_text=source,
            humanized_text=target,
            before_metrics=self.detector.score_text(source),
            after_metrics=self.detector.score_text(target),
            iterations_used=1,
            modified=source != target,
        )


class DocumentRoundTripTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pdf_overflow_preserves_original_and_reports_saved_edits(self):
        source = self.root / "in.pdf"
        target = self.root / "out.pdf"
        keep = "We recorded 42 samples at 12 sites."
        change = "We used two methods in order to verify the result."
        replacement = "We used two methods to verify the result."
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((42, 60), keep)
            page.insert_text((42, 110), change)
            doc.save(source)
        handler = PDFHandler(humanizer=FixedRewriter({keep: "long " * 200, change: replacement}))
        results = handler.process_document(source, target)
        self.assertCountEqual(handler.extract_blocks(target), [keep, replacement])
        self.assertEqual([r.humanized_text for r in results], [keep, replacement])
        self.assertEqual([r.modified for r in results], [False, True])
        self.assertEqual(results[0].after_metrics, results[0].before_metrics)

    def test_word_preserves_citation_runs_and_field_codes(self):
        doc = Document()
        plain = doc.add_paragraph()
        plain.add_run("In order to ")
        plain.add_run("compare the models, we used paired samples.")
        with_cite = doc.add_paragraph("A test was performed in order to verify the original result")
        with_cite.add_run("[14]").font.superscript = True
        with_cite.add_run(".")
        with_field = doc.add_paragraph("In order to validate this result, see ")
        field_run = with_field.add_run()
        field_node = OxmlElement("w:instrText")
        field_node.text = " REF _Ref42 "
        field_run._r.append(field_node)
        with_field.add_run("Fig. 4.")
        expected = [paragraph._p.xml for paragraph in (with_cite, with_field)]
        source = self.root / "in.docx"
        target = self.root / "out.docx"
        doc.save(source)
        replacements = {p.text: p.text.replace("In order to", "To").replace("in order to", "to")
                        for p in doc.paragraphs}
        handler = DocxHandler(humanizer=FixedRewriter(replacements))
        results = handler.process_document(source, target)
        paragraphs = Document(target).paragraphs
        self.assertEqual(paragraphs[0].text, replacements[plain.text])
        self.assertEqual([p._p.xml for p in paragraphs[1:]], expected)
        self.assertEqual([r.humanized_text for r in results], [p.text for p in paragraphs])
        self.assertEqual([r.modified for r in results], [True, False, False])


if __name__ == "__main__":
    unittest.main()
