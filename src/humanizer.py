"""Conservative, deterministic English prose edits for academic documents."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Callable

from src.detector import AcademicAIDetector, DetectionMetrics


# Only local substitutions with the same grammatical role. In particular, leave
# scientific significance, evidential verbs, modality and the order of clauses alone.
PLAIN_FORMS = {
    "in order to": "to",
    "due to the fact that": "because",
    "in the event that": "if",
    "for the purpose of": "for",
    "at the present time": "currently",
    "in close proximity to": "near",
    "with the exception of": "except for",
    "on a daily basis": "daily",
    "on a weekly basis": "weekly",
    "on a monthly basis": "monthly",
    "in the majority of cases": "in most cases",
    "in the absence of": "without",
    "in the vicinity of": "near",
    "as a consequence of": "because of",
    "despite the fact that": "although",
    "in spite of the fact that": "although",
    "in comparison with": "compared with",
    "in comparison to": "compared to",
    "make use of": "use",
    "makes use of": "uses",
    "making use of": "using",
    "made use of": "used",
    "at this point in time": "now",
    "on an annual basis": "annually",
    "utilise": "use",
    "utilises": "uses",
    "utilised": "used",
    "utilising": "using",
    "utilize": "use",
    "utilizes": "uses",
    "utilized": "used",
    "utilizing": "using",
}

# Match opaque spans before looking for editable phrases. An unclosed quote or
# literal protects the rest of the paragraph. Identifiers retain their spelling.
TOKENS = re.compile(
    r"(?P<opaque>"
    r"https?://\S+|www\.\S+|\b10\.\d{4,9}/\S+"
    # Consume the whole identifier before a word inside it can match.
    r"|(?<![\w.+%-])[\w.+%-]+@[\w.-]+\.\w+|\b\w+(?:\.[\w-]+)+"
    r"|\\[a-zA-Z]+|\\\(.*?(?:\\\)|\Z)|\\\[.*?(?:\\\]|\Z)"
    r"|\b\w+=[^\s,;]+|\b\w+(?=[ \t]*\()"
    r"|`{3}.*?(?:`{3}|\Z)|`[^`]*(?:`|\Z)"
    r"|\$\$.*?(?:\$\$|\Z)|(?<!\\)\$(?:\\.|[^$])*(?:\$|\Z)"
    r'|"[^"]*(?:"|\Z)|“[^”]*(?:”|\Z)|«[^»]*(?:»|\Z)'
    r"|‘.*?(?:’(?!\w)|\Z)|(?<!\w)'.*?(?:'(?!\w)|\Z)"
    r")|(?P<open>[(\[{])|(?P<close>[)\]}])"
    r"|(?P<phrase>(?<!::)(?<![\w'’/@#%+\\=-])(?:"
    + "|".join(r"[ \t]+".join(map(re.escape, phrase.split())) for phrase in PLAIN_FORMS)
    + r")(?![\w'’/@#%+\\=-]|\.\w|::))",
    re.IGNORECASE | re.DOTALL,
)
REFERENCE_ENTRY = re.compile(r"^\s*(?:\[\d+\]\s+|(?:\d+\.\s+)?[\w’'-]+,\s+[A-Z]\.)")


@dataclass
class HumanizationResult:
    original_text: str
    humanized_text: str
    before_metrics: DetectionMetrics
    after_metrics: DetectionMetrics
    iterations_used: int
    modified: bool


def _find_edits(text: str) -> list[tuple[int, int, str]]:
    edits = []
    depth = 0
    for token in TOKENS.finditer(text):
        if token.lastgroup == "open":
            depth += 1
        elif token.lastgroup == "close":
            depth = max(0, depth - 1)
        elif token.lastgroup == "phrase" and depth == 0:
            original = token.group()
            # Mixed case, title case and capitalized identifiers can be names.
            if not (original.islower() or original[1:].islower()):
                continue
            # Unicode re.IGNORECASE also matches dotted/dotless I, long s and
            # Kelvin signs. Only apply the exact English rules in the table.
            replacement = PLAIN_FORMS.get(" ".join(original.lower().split()))
            if replacement is None or not original.isascii():
                continue
            if original[0].isupper():
                replacement = replacement.capitalize()
            edits.append((token.start(), token.end(), replacement))
    return edits


def _apply_edits(original: str, edits: list[tuple[int, int, str]]) -> str:
    pieces = []
    cursor = 0
    for start, end, replacement in edits:
        pieces.extend((original[cursor:start], replacement))
        cursor = end
    pieces.append(original[cursor:])
    return "".join(pieces)


class AcademicHumanizer:
    """Evaluate bounded, source-based candidates and keep a non-worsening edit."""

    def __init__(
        self,
        detector: AcademicAIDetector,
        threshold: float = 15.0,
        max_loops: int = 4,
        style: str = "academic",
        max_len_deviation: float = 0.14,
    ) -> None:
        self.detector = detector
        self.threshold = threshold
        self.max_loops = max_loops
        self.style = style
        # Legacy parameter caps expansion, and all current edits shorten text.
        self.max_len_deviation = max_len_deviation

    def humanize_paragraph(
        self,
        text: str,
        step_callback: Callable[[int, DetectionMetrics], None] | None = None,
    ) -> HumanizationResult:
        before = self.detector.score_text(text)
        result = HumanizationResult(text, text, before, before, 0, False)
        if self.max_loops <= 0 or not before.has_prose or REFERENCE_ENTRY.match(text):
            return result
        edits = _find_edits(text)
        if not edits:
            return result

        # Try the full edit first, then smaller sets if necessary. Each
        # candidate starts from the source, so successive rounds cannot drift.
        pending = deque([(0, len(edits))])
        while pending and result.iterations_used < self.max_loops:
            start, end = pending.popleft()
            candidate = _apply_edits(text, edits[start:end])
            metrics = self.detector.score_text(candidate)
            result.iterations_used += 1
            if step_callback:
                step_callback(result.iterations_used, metrics)
            if metrics.has_prose and (metrics.style_score, len(candidate)) < (
                result.after_metrics.style_score, len(result.humanized_text)
            ):
                result.humanized_text = candidate
                result.after_metrics = metrics
                result.modified = True
                if metrics.style_score <= self.threshold:
                    break
            if end - start > 1:
                middle = (start + end) // 2
                pending.extend(((start, middle), (middle, end)))
        return result

    def humanize(self, text: str) -> str:
        """Backward compatibility helper for plain text transformations."""
        return self.humanize_paragraph(text).humanized_text


TextHumanizer = AcademicHumanizer
