"""PDF text extraction and conservative replacement within existing block bounds."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz

from src.detector import AcademicAIDetector
from src.handlers.base import rewrite_blocks
from src.humanizer import AcademicHumanizer, HumanizationResult


@dataclass
class PDFTextBlock:
    page_index: int
    bbox: tuple[float, float, float, float]
    text: str
    font_code: str
    css_family: str
    font_size: float
    line_height_ratio: float
    is_bold: bool
    is_italic: bool
    rgb_color: tuple[float, float, float]
    align: int
    editable: bool = True


class PDFHandler:
    """Rewrite only text blocks that can be rendered without deleting neighboring content."""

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

    @staticmethod
    def _srgb_int_to_floats(color_int: int) -> tuple[float, float, float]:
        r = ((color_int >> 16) & 255) / 255.0
        g = ((color_int >> 8) & 255) / 255.0
        b = (color_int & 255) / 255.0
        return (round(r, 4), round(g, 4), round(b, 4))

    @staticmethod
    def _map_font_attributes(raw_font: str, flags: int) -> tuple[str, str, bool, bool]:
        lowered = raw_font.lower()
        is_bold = bool(flags & 16) or any(k in lowered for k in ("bold", "medi", "cmbx", "heavy", "black"))
        is_italic = bool(flags & 2) or any(k in lowered for k in ("ital", "obli", "cmti", "sl"))

        is_mono = any(k in lowered for k in ("cour", "mono", "consol", "cmtt", "typewriter"))
        is_sans = any(k in lowered for k in ("helv", "arial", "sans", "calibri", "cmss", "roboto", "inter"))

        if is_mono:
            css = "monospace"
            code = "cobi" if (is_bold and is_italic) else ("cobo" if is_bold else ("coit" if is_italic else "cour"))
        elif is_sans:
            css = "sans-serif"
            code = "hebi" if (is_bold and is_italic) else ("hebo" if is_bold else ("heit" if is_italic else "helv"))
        else:
            css = "serif"
            code = "tibi" if (is_bold and is_italic) else ("tibo" if is_bold else ("tiit" if is_italic else "tiro"))

        return code, css, is_bold, is_italic

    def _detect_block_alignment(self, lines: list[dict], block_bbox: tuple[float, float, float, float]) -> int:
        if len(lines) < 3:
            return fitz.TEXT_ALIGN_LEFT
        block_width = block_bbox[2] - block_bbox[0]
        if block_width <= 80.0:
            return fitz.TEXT_ALIGN_LEFT

        non_terminal = lines[:-1]
        right_gaps = [abs(block_bbox[2] - float(ln["bbox"][2])) for ln in non_terminal]
        tight_right_lines = sum(1 for gap in right_gaps if gap <= 6.5)

        if tight_right_lines / len(non_terminal) >= 0.65:
            return fitz.TEXT_ALIGN_JUSTIFY
        return fitz.TEXT_ALIGN_LEFT

    def _extract_page_blocks(self, page: fitz.Page, page_index: int) -> list[PDFTextBlock]:
        page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
        extracted: list[PDFTextBlock] = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            lines = block.get("lines", [])
            if not lines:
                continue

            editable = page.rotation == 0
            line_strings: list[str] = []
            font_size_weights: dict[float, int] = {}
            font_sig_weights: dict[tuple[str, int], int] = {}
            color_weights: dict[int, int] = {}
            line_y_origins: list[float] = []

            for line in lines:
                if tuple(line.get("dir", (1, 0))) != (1, 0):
                    editable = False
                l_bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                line_y_origins.append(float(l_bbox[1]))
                span_texts: list[str] = []

                for span in line.get("spans", []):
                    txt = span.get("text", "")
                    if not txt:
                        continue
                    if span.get("alpha", 255) != 255 or int(span.get("flags", 0)) & 1:
                        editable = False
                    span_texts.append(txt)
                    w = len(txt.strip()) or 1
                    sz = round(float(span.get("size", 10.5)), 2)
                    fn = str(span.get("font", "Times-Roman"))
                    fl = int(span.get("flags", 0))
                    col = int(span.get("color", 0))

                    font_size_weights[sz] = font_size_weights.get(sz, 0) + w
                    font_sig_weights[(fn, fl)] = font_sig_weights.get((fn, fl), 0) + w
                    color_weights[col] = color_weights.get(col, 0) + w

                joined_line = "".join(span_texts).strip()
                if joined_line:
                    if line_strings and line_strings[-1].endswith("-") and not line_strings[-1].endswith("--"):
                        # A line-ending hyphen can be part of a technical term.
                        editable = False
                        line_strings[-1] += joined_line
                    else:
                        line_strings.append(joined_line)

            full_text = " ".join(line_strings).strip()
            if not full_text:
                continue

            dominant_size = max(font_size_weights, key=font_size_weights.get) if font_size_weights else 10.5
            dominant_fn, dominant_flags = (
                max(font_sig_weights, key=font_sig_weights.get)
                if font_sig_weights
                else ("Times-Roman", 0)
            )
            dominant_color = max(color_weights, key=color_weights.get) if color_weights else 0

            if len(line_y_origins) >= 2 and dominant_size > 0:
                diffs = [
                    line_y_origins[i] - line_y_origins[i - 1]
                    for i in range(1, len(line_y_origins))
                    if (line_y_origins[i] - line_y_origins[i - 1]) > dominant_size * 0.7
                ]
                avg_leading = sum(diffs) / len(diffs) if diffs else dominant_size * 1.2
                lh_ratio = round(max(1.05, min(1.65, avg_leading / dominant_size)), 3)
            else:
                lh_ratio = 1.18

            bbox_raw = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))

            font_code, css_family, is_bold, is_italic = self._map_font_attributes(dominant_fn, dominant_flags)
            align = self._detect_block_alignment(lines, bbox)

            extracted.append(
                PDFTextBlock(
                    page_index=page_index,
                    bbox=bbox,
                    text=full_text,
                    font_code=font_code,
                    css_family=css_family,
                    font_size=dominant_size,
                    line_height_ratio=lh_ratio,
                    is_bold=is_bold,
                    is_italic=is_italic,
                    rgb_color=self._srgb_int_to_floats(dominant_color),
                    align=align,
                    editable=(editable and len(font_size_weights) == 1 and
                              len(font_sig_weights) == 1 and len(color_weights) == 1),
                )
            )

        return extracted

    def extract_blocks(self, input_path: Path) -> list[str]:
        doc = fitz.open(str(input_path))
        try:
            texts: list[str] = []
            for page_idx in range(len(doc)):
                blocks = self._extract_page_blocks(doc[page_idx], page_idx)
                texts.extend(b.text for b in blocks if b.text.strip())
            return texts
        finally:
            doc.close()

    def extract_text(self) -> str:
        """Backward compatibility method for legacy callers."""
        if hasattr(self, "file_path"):
            return "\n".join(self.extract_blocks(self.file_path))
        raise AttributeError("No file_path provided at initialization")

    @staticmethod
    def _fitted_shape(page: fitz.Page, block: PDFTextBlock, new_text: str):
        """Build a complete replacement before scheduling deletion of the original."""
        if not new_text.strip() or not all(32 <= ord(char) <= 126 for char in new_text):
            # The replacement fonts are Base-14 fonts, with limited glyph coverage.
            return None
        bounds = fitz.Rect(block.bbox)
        if bounds.is_empty or not page.rect.contains(bounds):
            return None
        for delta in (0.0, -0.1, -0.2, -0.35, -0.5, -0.75, -1.0, -1.25):
            size = round(block.font_size + delta, 2)
            if size < 5.5:
                break
            if any(fitz.get_text_length(word, fontname=block.font_code, fontsize=size) > bounds.width
                   for word in new_text.split()):
                continue
            shape = page.new_shape()
            remaining = shape.insert_textbox(
                bounds, new_text, fontsize=size, fontname=block.font_code,
                color=block.rgb_color, align=block.align,
            )
            if remaining >= 0:
                return shape
        return None

    def _editable_page_blocks(self, page: fitz.Page, page_index: int) -> list[PDFTextBlock]:
        blocks = self._extract_page_blocks(page, page_index)
        annotations = list(page.annots() or ())
        # apply_redactions() would also apply any pending redaction made by the author.
        has_redactions = any(a.type[0] == fitz.PDF_ANNOT_REDACT for a in annotations)
        protected = [a.rect for a in annotations] + [link["from"] for link in page.get_links()]
        bounds = [fitz.Rect(b.bbox) for b in blocks]
        for index, block in enumerate(blocks):
            overlaps = any(
                index != other and bounds[index].intersects(rect)
                for other, rect in enumerate(bounds)
            )
            if has_redactions or overlaps or any(bounds[index].intersects(rect) for rect in protected):
                block.editable = False
        return blocks

    def process_document(
        self,
        input_path: Path,
        output_path: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[HumanizationResult]:
        if self.humanizer is None:
            self.humanizer = AcademicHumanizer(detector=self.detector)

        doc = fitz.open(str(input_path))
        try:
            blocks = [
                block for page_index, page in enumerate(doc)
                for block in self._editable_page_blocks(page, page_index)
            ]
            results = rewrite_blocks(
                ((block.text, block.editable) for block in blocks),
                self.detector, self.humanizer, self.max_workers, progress_callback,
            )
            by_page: dict[int, list[int]] = {}
            for index, block in enumerate(blocks):
                if results[index].modified:
                    by_page.setdefault(block.page_index, []).append(index)

            for page_index, indexes in by_page.items():
                page = doc[page_index]
                replacements = []
                for index in indexes:
                    block, result = blocks[index], results[index]
                    shape = self._fitted_shape(page, block, result.humanized_text)
                    if shape is None:
                        results[index] = replace(
                            result, humanized_text=result.original_text,
                            after_metrics=result.before_metrics, modified=False,
                        )
                    else:
                        replacements.append((block, shape))
                if not replacements:
                    continue
                for block, _ in replacements:
                    page.add_redact_annot(fitz.Rect(block.bbox), fill=False)
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_NONE,
                    graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                )
                for _, shape in replacements:
                    shape.commit()

            output_path.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(output_path), garbage=3, deflate=True)
            return results
        finally:
            doc.close()

    def process_and_save(self, output_path: Path, transform_func: Callable[[str], str]) -> None:
        """Backward compatibility method for legacy callers."""
        if not hasattr(self, "file_path"):
            raise AttributeError("No file_path provided at initialization")
        if self.humanizer is None:
            self.humanizer = AcademicHumanizer(detector=self.detector)
        self.process_document(self.file_path, output_path)
