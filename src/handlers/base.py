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


def section_boundary(text: str):
    if _REFERENCE_HEADING.fullmatch(text.strip()):
        return "references"
    if _APPENDIX_HEADING.fullmatch(text.strip()):
        return "appendix"
    return None


_FENCE = re.compile(r"^[ \t]*(?P<run>`{3,}|~{3,})(?P<tail>.*)$")


def body_blocks(blocks: Iterable[tuple[str, bool]]):
    """Share code and reference boundaries across preview, scoring and saving."""
    in_references = False
    fence = None
    for text, editable in blocks:
        protected = fence is not None
        for line in text.splitlines():
            match = _FENCE.match(line)
            if not match:
                continue
            protected = True
            run = match["run"]
            if fence is None:
                fence = run
            elif run.startswith(fence) and not match["tail"].strip():
                fence = None
        if protected:
            yield text, False
            continue
        section = section_boundary(text)
        if section == "references":
            in_references = True
        elif section == "appendix":
            in_references = False
            editable = False
        yield text, editable and not in_references


def rewrite_blocks(
    blocks: Iterable[tuple[str, bool]],
    detector: AcademicAIDetector,
    humanizer: AcademicHumanizer,
    max_workers: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[HumanizationResult]:
    """Preserve bibliographies and unsupported blocks; keep input order for reconstruction."""
    tasks = list(body_blocks(blocks))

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
