"""Word document extraction and in-place editing of plain-text paragraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

from src.detector import AcademicAIDetector
from src.handlers.base import rewrite_blocks
from src.humanizer import AcademicHumanizer, HumanizationResult


class DocxHandler:
    """Scan body paragraphs, including tables, and preserve complex inline content."""

    def __init__(
        self,
        detector: AcademicAIDetector | None = None,
        humanizer: AcademicHumanizer | None = None,
        max_workers: int = 8,
    ) -> None:
        if isinstance(detector, (str, Path)):
            self.file_path = Path(detector)
            self.detector = AcademicAIDetector()
        else:
            self.detector = detector or AcademicAIDetector()
        self.humanizer = humanizer
        self.max_workers = max_workers

    def collect_all_paragraphs(self, doc: Document) -> list[Paragraph]:
        paragraphs = (Paragraph(element, doc) for element in doc.element.body.iter(qn("w:p")))
        return [p for p in paragraphs if p.text.strip()]

    @staticmethod
    def _can_edit(paragraph: Paragraph) -> bool:
        # Proportional word redistribution moves superscripts, hyperlinks and field results
        # onto other words. Edit only regular text runs that share one character style.
        if any(node.tag in {qn("w:ins"), qn("w:del"), qn("w:sdt")}
               for node in paragraph._p.iterancestors()):
            return False
        if any(child.tag not in {qn("w:pPr"), qn("w:r")} for child in paragraph._p):
            return False
        styles = set()
        for run in paragraph.runs:
            if any(child.tag not in {qn("w:rPr"), qn("w:t")} for child in run._r):
                return False
            if run.font.superscript or run.font.subscript:
                return False
            if run.text:
                styles.add(str(run._r.rPr.xml) if run._r.rPr is not None else "")
        return len(styles) == 1

    @classmethod
    def redistribute_text_across_runs(cls, paragraph: Paragraph, new_text: str) -> None:
        if new_text == paragraph.text or not new_text.strip() or not cls._can_edit(paragraph):
            return
        text_runs = [run for run in paragraph.runs if run.text]
        text_runs[0].text = new_text
        for run in text_runs[1:]:
            run.text = ""

    def extract_blocks(self, input_path: Path) -> list[str]:
        doc = Document(str(input_path))
        paragraphs = self.collect_all_paragraphs(doc)
        return [p.text.strip() for p in paragraphs if p.text.strip()]

    def extract_text(self) -> str:
        """Backward compatibility method for legacy callers."""
        if hasattr(self, "file_path"):
            return "\n".join(self.extract_blocks(self.file_path))
        raise AttributeError("No file_path provided at initialization")

    def process_and_save(self, output_path: Path, transform_func: Callable[[str], str]) -> None:
        """Backward compatibility method for legacy callers."""
        if not hasattr(self, "file_path"):
            raise AttributeError("No file_path provided at initialization")
        doc = Document(str(self.file_path))
        paragraphs = self.collect_all_paragraphs(doc)
        for p in paragraphs:
            if p.text.strip():
                new_text = transform_func(p.text)
                self.redistribute_text_across_runs(p, new_text)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path))

    def process_document(
        self,
        input_path: Path,
        output_path: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[HumanizationResult]:
        if self.humanizer is None:
            self.humanizer = AcademicHumanizer(detector=self.detector)

        doc = Document(str(input_path))
        paragraphs = self.collect_all_paragraphs(doc)
        results = rewrite_blocks(
            ((p.text, self._can_edit(p)) for p in paragraphs),
            self.detector, self.humanizer, self.max_workers, progress_callback,
        )
        for paragraph, result in zip(paragraphs, results):
            if result.modified:
                self.redistribute_text_across_runs(paragraph, result.humanized_text)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path))
        return results
