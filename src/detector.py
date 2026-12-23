"""Local, rule-based measurements of English prose style.

The main score is the percentage of analyzed tokens covered by listed phrases.
These measurements have no fitted or validated relationship to authorship.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

# Phrase membership is sufficient for coverage. No source-specific weights are used.
STYLE_PHRASES = (
    "delve into", "delves into", "testament to", "crucial role", "vital role",
    "pivotal role", "important role", "key role", "moreover", "furthermore", "consequently",
    "additionally", "therefore", "however", "nonetheless", "nevertheless",
    "it is important to note", "it is worth noting", "tapestry", "intricate interplay",
    "shed light on", "pave the way", "underscores", "in conclusion", "a myriad of",
    "paradigm shift", "seamless integration", "seamlessly", "holistic approach", "holistic",
    "groundbreaking", "in the realm of", "meticulously", "ever-evolving", "multifaceted",
    "nuanced", "comprehensive", "notably", "significantly", "demonstrates", "exhibits",
    "facilitates", "facilitate", "utilizing", "utilize", "utilizes", "leveraging",
    "leverage", "synergy", "cornerstone", "paramount", "poised to", "landscape", "robust",
    "scalable", "streamline", "streamlines", "empower", "empowers", "enhance", "enhances",
    "enhancing", "optimize", "optimizing", "ensure", "ensures", "ensuring", "provides a",
    "allows for", "enables", "designed to", "aims to", "focuses on", "in order to",
    "due to the", "as well as", "such as", "based on", "associated with",
)

# Prefer the longer match when one phrase contains another, e.g. "holistic approach".
# Hyphenated words and contractions are single tokens and must match in full.
WORD_REGEX = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
PHRASE_PATTERN = re.compile(
    r"(?<!\w)(?<!\w[-'’])(?:"
    + "|".join(
        r"\s+".join(map(re.escape, phrase.split()))
        for phrase in sorted(STYLE_PHRASES, key=len, reverse=True)
    )
    + r")(?!\w|[-'’]\w)",
    re.IGNORECASE,
)
ABBREV_PROTECT_REGEX = re.compile(
    r"\b(et\s+al|e\.g|i\.e|Fig|Figs|Eq|Eqs|Dr|Prof|Mr|Mrs|Ms|vs|etc|No|Vol|pp|ch|sec)\.",
    re.IGNORECASE,
)
SENTENCE_BOUNDARY_REGEX = re.compile(r"(?<=[.!?])\s+")
HEADING_OR_NOISE_REGEX = re.compile(
    r"^(?:chapter\s+\d+|section\s+\d+|table\s+of\s+contents|list\s+of\s+(?:figures|tables)|"
    r"references|bibliography|appendix|abstract|acknowledg(?:e)?ments|declaration|certificate|"
    r"\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s\-–:&/]{1,65}|"
    r".*\.{4,}\s*\d+)$",
    re.IGNORECASE,
)


@dataclass
class DetectionMetrics:
    """Legacy numeric fields are retained for API compatibility.

    ai_probability and cyan_ai_score hold the local phrase coverage. The old
    purple_paraphrase_score holds adjacent opener repetition on the same 0–100
    scale. perplexity_proxy holds the percentage of distinct tokens. None of
    these fields is an authorship probability or language-model perplexity.
    """

    text: str
    ai_probability: float
    cyan_ai_score: float
    purple_paraphrase_score: float
    perplexity_proxy: float
    burstiness: float
    syntactic_symmetry: float
    synthetic_density: float
    flagged_phrases: list[str] = field(default_factory=list)
    sentence_count: int = 0
    word_count: int = 0
    matched_word_count: int = 0
    analyzed_block_count: int = 0
    excluded_block_count: int = 0

    @property
    def has_prose(self) -> bool:
        return self.word_count > 0

    @property
    def style_score(self) -> float:
        return self.ai_probability

    @property
    def lexical_diversity(self) -> float:
        return self.perplexity_proxy


class AcademicAIDetector:
    """Measures phrase coverage and sentence patterns in eligible English prose."""

    def is_heading_or_metadata(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped or HEADING_OR_NOISE_REGEX.fullmatch(stripped):
            return True
        if not any(char.isalpha() for char in stripped):
            return True
        words = stripped.split()
        if stripped.isupper() and len(words) <= 14:
            return True
        # Short unpunctuated blocks are usually titles or labels in extracted PDFs.
        if len(words) <= 10:
            tail = stripped.rstrip("\"'”’)]")
            return not tail.endswith((".", "!", "?", ":", ";"))
        return False

    def split_sentences(self, text: str) -> list[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []
        # Remove abbreviations' terminal dots only while finding sentence boundaries.
        protected = ABBREV_PROTECT_REGEX.sub(r"\1<DOT>", cleaned)
        return [
            sentence.replace("<DOT>", ".")
            for sentence in SENTENCE_BOUNDARY_REGEX.split(protected)
            if WORD_REGEX.search(sentence)
        ]

    def tokenize(self, text: str) -> list[str]:
        return [m.group(0).lower() for m in WORD_REGEX.finditer(text)]

    def _classify_opener_signature(self, sentence: str) -> str:
        match = WORD_REGEX.search(sentence)
        if not match:
            return "EMPTY"
        w0 = match.group().lower()
        if w0 in {
            "however", "moreover", "furthermore", "consequently", "therefore", "additionally",
            "thus", "hence", "notably", "specifically", "similarly", "conversely", "meanwhile",
        }:
            return "CONJ_ADV"
        if w0 in {"the", "a", "an", "this", "these", "that", "those", "each", "every", "all"}:
            return "DET_NP"
        if w0 in {"although", "while", "whereas", "because", "since", "if", "when", "despite"}:
            return "SUB_CLAUSE"
        if w0 in {"in", "on", "at", "by", "for", "with", "from", "under", "through", "during", "across"}:
            return "PREP_PHRASE"
        if w0 in {"it", "we", "they", "he", "she", "one", "there", "our"}:
            return "PRON_SUBJ"
        if w0.endswith(("ing", "ed")):
            return "PARTICIPLE"
        return "LEXICAL_HEAD"

    def calculate_perplexity_proxy(self, tokens: list[str], text: str) -> float:
        """Compatibility API for the distinct-token percentage (type-token ratio)."""
        return round(100 * len(set(tokens)) / len(tokens), 2) if tokens else 0.0

    def calculate_burstiness_and_pacing(self, sentences: list[str]) -> tuple[float, float]:
        """Relative sentence-length variation and share of lengths within 13–28 words."""
        lengths = [len(self.tokenize(sentence)) for sentence in sentences]
        if not lengths:
            return 0.0, 0.0
        band_share = sum(13 <= length <= 28 for length in lengths) / len(lengths)
        if len(lengths) == 1 or not any(lengths):
            return 0.0, band_share

        mean_length = statistics.mean(lengths)
        cv = statistics.stdev(lengths) / mean_length
        differences = [abs(first - second) for first, second in zip(lengths, lengths[1:])]
        relative_change = statistics.mean(differences) / mean_length
        return round(0.55 * cv + 0.45 * relative_change, 4), round(band_share, 4)

    def calculate_syntactic_symmetry(self, sentences: list[str]) -> float:
        """Fraction of adjacent sentence pairs with the same opener category."""
        if len(sentences) < 2:
            return 0.0
        openers = [self._classify_opener_signature(sentence) for sentence in sentences]
        repeated = sum(first == second for first, second in zip(openers, openers[1:]))
        return round(repeated / (len(openers) - 1), 4)

    @staticmethod
    def _matched_words(text: str) -> tuple[int, list[str]]:
        phrases = {}
        matched_words = 0
        for match in PHRASE_PATTERN.finditer(text):
            phrase = " ".join(match.group().lower().split())
            matched_words += len(phrase.split())
            phrases[phrase] = None
        return matched_words, list(phrases)

    def calculate_synthetic_and_purple_risk(
        self, text: str, tokens: list[str]
    ) -> tuple[float, float, list[str]]:
        """Compatibility API returning phrase coverage, zero, and matched phrases."""
        count, phrases = self._matched_words(text)
        coverage = round(100 * count / len(tokens), 3) if tokens else 0.0
        return coverage, 0.0, phrases

    def score_text(self, text: str) -> DetectionMetrics:
        """Measure a passage, treating blank lines as paragraph boundaries."""
        return self._score_blocks(re.split(r"\n\s*\n", text) if text else [], text)

    def score_document(self, blocks: list[str]) -> DetectionMetrics:
        """Measure the full eligible text once, without overlapping windows."""
        return self._score_blocks(blocks)

    def _score_blocks(self, blocks: list[str], original_text: str | None = None) -> DetectionMetrics:
        prose = [block.strip() for block in blocks if not self.is_heading_or_metadata(block)]
        text = "\n\n".join(prose)
        tokens = self.tokenize(text)
        sentences = self.split_sentences(text)
        # A wrapped line may continue a phrase. A new paragraph cannot.
        counts = [self._matched_words(block) for block in prose]
        matched_count = sum(count for count, _ in counts)
        phrases = list(dict.fromkeys(phrase for _, matches in counts for phrase in matches))
        coverage = round(100 * matched_count / len(tokens), 1) if tokens else 0.0
        burstiness, _ = self.calculate_burstiness_and_pacing(sentences)
        symmetry = self.calculate_syntactic_symmetry(sentences)
        return DetectionMetrics(
            text=text if original_text is None else original_text,
            ai_probability=coverage,
            cyan_ai_score=coverage,
            purple_paraphrase_score=round(100 * symmetry, 1),
            perplexity_proxy=self.calculate_perplexity_proxy(tokens, text),
            burstiness=burstiness,
            syntactic_symmetry=symmetry,
            synthetic_density=coverage,
            flagged_phrases=phrases,
            sentence_count=len(sentences),
            word_count=len(tokens),
            matched_word_count=matched_count,
            analyzed_block_count=len(prose),
            excluded_block_count=len(blocks) - len(prose),
        )

    def analyze(self, text: str) -> dict:
        """Legacy normalized style score, with coverage status for empty input."""
        metrics = self.score_text(text)
        return {
            "score": round(metrics.style_score / 100.0, 2),
            "matches": metrics.flagged_phrases,
            "sentence_variance": metrics.burstiness,
            "has_prose": metrics.has_prose,
        }


AIDetector = AcademicAIDetector
