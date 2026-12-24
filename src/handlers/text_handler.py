"""UTF-8 documents with paragraph spacing and line endings preserved."""
from __future__ import annotations

from pathlib import Path

from src.handlers.base import _FENCE, rewrite_blocks, section_boundary
from src.humanizer import AcademicHumanizer


def split_parts(text):
    parts = []
    pending = []
    for line in text.splitlines(keepends=True):
        if not line.strip() or section_boundary(line) or _FENCE.match(line):
            if pending:
                parts.append("".join(pending))
                pending.clear()
            parts.append(line)
        else:
            pending.append(line)
    if pending:
        parts.append("".join(pending))
    return parts


class TextHandler:
    def __init__(self, detector, humanizer=None):
        self.detector = detector
        self.humanizer = humanizer or AcademicHumanizer(detector)

    @staticmethod
    def _parts(path: Path):
        # Preserve a BOM, if present, and keep the exact separator bytes.
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
        return data.startswith(b"\xef\xbb\xbf"), split_parts(text)

    def extract_blocks(self, input_path):
        _, parts = self._parts(input_path)
        return [p for p in parts if p.strip()]

    def process_document(self, input_path, output_path, progress_callback=None):
        bom, parts = self._parts(input_path)
        indices = [i for i, part in enumerate(parts) if part.strip()]
        results = rewrite_blocks(((parts[i], True) for i in indices),
                                 self.detector, self.humanizer, 4, progress_callback)
        for i, result in zip(indices, results):
            parts[i] = result.humanized_text
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes("".join(parts).encode("utf-8-sig" if bom else "utf-8"))
        return results
