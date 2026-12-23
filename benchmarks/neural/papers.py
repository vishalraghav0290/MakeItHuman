"""Round-trip the six pinned ACL papers in a temporary directory."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.neural.corpora import SOURCES, verify
from src.cli import _document_metrics
from src.evaluation import _integrity
from src.handlers.base import body_blocks
from src.handlers.pdf_handler import PDFHandler, fitz
from src.neural import AbstractScorer


def normalized(blocks):
    return Counter(" ".join(t.split()) for t in blocks)


def check(source, target, model):
    verify(source)
    pdf = PDFHandler()
    original = pdf.extract_blocks(source)
    results = pdf.process_document(source, target)
    reopened = pdf.extract_blocks(target)
    suggestions = sum(pdf.humanizer.humanize_paragraph(t).modified
                      for t, eligible in body_blocks((text, True) for text in original) if eligible)
    if original != [r.original_text for r in results]:
        raise ValueError(f"Source mismatch for {source}")
    if normalized(reopened) != normalized(r.humanized_text for r in results):
        raise ValueError(f"Unexpected text after saving {source}")
    if any(_integrity(r.original_text, r.humanized_text) for r in results):
        raise ValueError(f"Marker changes in {source}")

    with fitz.open(source) as a, fitz.open(target) as b:
        if len(a) != len(b):
            raise ValueError(f"Page count changed in {source}")
        changed_pages = set()
        offset = 0
        for i, page in enumerate(a):
            blocks = pdf._extract_page_blocks(page, i)
            expected = results[offset:offset+len(blocks)]
            offset += len(blocks)
            if page.rect != b[i].rect:
                raise ValueError(f"Page dimensions changed on {source} page {i+1}")
            if any(r.modified for r in expected):
                changed_pages.add(i)
            elif page.get_pixmap().samples != b[i].get_pixmap().samples:
                raise ValueError(f"Unexpected visual difference on {source} page {i+1}")
        pages = len(a)
    verify(source)

    def score(blocks):
        result = model.score(_document_metrics(pdf.detector, blocks).text)
        if result is None or result.windows < 2:
            raise ValueError("Expected a full paper")
        return {"windows": result.windows, "experimental_average": round(result.combined, 6)}

    return {"pages": pages, "blocks": len(original), "rewritten": sum(r.modified for r in results),
            "suggested_blocks": suggestions,
            "unchanged_pages_pixel_checked": pages - len(changed_pages),
            "original": score(original), "saved": score(reopened)}


def run(folder):
    model = AbstractScorer()
    with TemporaryDirectory() as tmp:
        return {file: check(folder / file, Path(tmp) / file, model)
                for file in SOURCES if file.endswith(".pdf")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), indent=2))
