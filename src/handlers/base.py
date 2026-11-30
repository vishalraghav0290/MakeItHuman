from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Iterable

from src.detector import AcademicAIDetector
from src.humanizer import AcademicHumanizer, HumanizationResult

class BaseDocumentHandler(ABC):
    """
    Abstract base handler establishing the contract for document extractors
    and reconstructors across various file formats.
    """

    def __init__(self, file_path: Path):
        self.file_path = file_path
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

    @abstractmethod
    def extract_text(self) -> str:
        """
        Extracts raw textual content from the document.
        """
        pass

    @abstractmethod
    def process_and_save(self, output_path: Path, transform_func: Callable[[str], str]) -> None:
        """
        Applies the transformation function to the text in the document
        while preserving document formatting/structure where possible,
        and saves to the output path.
        """
        pass


_REFERENCE_HEADING = re.compile(
    r"^(?:(?:section\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)]?\s+)?"
    r"(?:references|bibliography|works cited|literature cited)[:.]?$",
    re.IGNORECASE,
)
_APPENDIX_HEADING = re.compile(
    r"^(?:appendices|appendix(?:\s+[a-z0-9]+)?(?:\s*[:.\-–—]\s*.+)?)$",
    re.IGNORECASE,
)


def rewrite_blocks(
    blocks: Iterable[tuple[str, bool]],
    detector: AcademicAIDetector,
    humanizer: AcademicHumanizer,
    max_workers: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[HumanizationResult]:
    """Preserve bibliographies and unsupported blocks; keep input order for reconstruction."""
    tasks = []
    in_references = False
    for text, editable in blocks:
        heading = text.strip()
        if _REFERENCE_HEADING.fullmatch(heading):
            in_references = True
        elif _APPENDIX_HEADING.fullmatch(heading):
            in_references = False
            editable = False
        tasks.append((text, editable and not in_references))

    def rewrite(task: tuple[str, bool]) -> HumanizationResult:
        text, editable = task
        if editable:
            return humanizer.humanize_paragraph(text)
        metrics = detector.score_text(text)
        return HumanizationResult(text, text, metrics, metrics, 0, False)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for result in pool.map(rewrite, tasks):
            results.append(result)
            if progress_callback:
                progress_callback(len(results), len(tasks))
    return results
