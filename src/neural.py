"""Portable inference for English academic abstracts. No network or model downloads."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import numpy as np

WEIGHTS = Path(__file__).with_name("abstract_v1.npz")
WINDOW = 384
MIN_WORDS = 50
TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+(?:\.\d+)?|[^\s\w]", re.UNICODE)


def tokenize(text):
    clean = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return ["<num>" if t[0].isdigit() else t for t in TOKEN.findall(clean)]


def features(tokens):
    yield from tokens
    for a, b in zip(tokens, tokens[1:]):
        yield a + " " + b


def vector(tokens, vocab, idf):
    result = np.zeros(len(vocab), dtype=np.float32)
    for feature, count in Counter(features(tokens)).items():
        i = vocab.get(feature)
        if i is not None:
            result[i] = (1 + np.log(count)) * idf[i]
    result /= max(float(np.linalg.norm(result)), 1e-8)
    return result


def encode(tokens, vocab):
    # 0 pads a batch, 1 is the unknown word.
    return [vocab.get(t, 1) for t in tokens]


def windows(tokens):
    # Redistribute the tail to avoid assigning a score to a very short final fragment.
    parts = (len(tokens) + WINDOW - 1) // WINDOW
    for i in range(parts):
        yield tokens[len(tokens)*i//parts:len(tokens)*(i+1)//parts]


@dataclass(frozen=True)
class Score:
    mlp: float
    cnn: float
    combined: float
    windows: int
    assessment: str


def sigmoid(x):
    return float(1 / (1 + np.exp(-np.clip(x, -50, 50))))


class AbstractScorer:
    def __init__(self, path=WEIGHTS):
        # Plain data arrays only. No pickle or executable model objects.
        with np.load(path, allow_pickle=False) as saved:
            self.words = {w: i for i, w in enumerate(saved["words"].tolist(), 2)}
            self.terms = {w: i for i, w in enumerate(saved["terms"].tolist())}
            self.params = {k: saved[k].astype(np.float32) for k in saved.files
                           if k not in {"words", "terms"}}

    def logits(self, tokens):
        p = self.params
        x = vector(tokens, self.terms, p["idf"])
        for i in (0, 1):
            x = np.maximum(0, x @ p[f"w{i}"] + p[f"b{i}"])
        mlp = float((x @ p["w2"] + p["b2"])[0])

        x = p["embedding"][encode(tokens, self.words)]
        for i in (0, 1):
            # Same padding, with the same kernel order as Conv1d in training.
            padded = np.pad(x, ((1, 1), (0, 0)))
            neighbours = np.concatenate([padded[:-2], padded[1:-1], padded[2:]], axis=1)
            x = np.maximum(0, neighbours @ p[f"k{i}"] + p[f"c{i}"])
        pooled = np.concatenate([x.mean(0), x.max(0)])
        cnn = float((pooled @ p["out"] + p["bias"])[0])
        return mlp, cnn

    def score(self, text: str) -> Score | None:
        tokens = tokenize(text)
        words = [t for t in tokens if t[0].isalpha()]
        # Abstain on unfamiliar scripts and predominantly unknown words.
        # Vocabulary overlap is only a coarse screen, not language identification.
        if len(words) < MIN_WORDS or sum(w in self.words for w in words) < len(words) / 4:
            return None
        total = np.zeros(2)
        count = 0
        for part in windows(tokens):
            total += np.array(self.logits(part)) * len(part)
            count += 1
        logits = total / len(tokens)
        mlp, cnn = map(sigmoid, logits)
        slope, intercept, cutoff = self.params["calibration"]
        combined = sigmoid(slope * logits.mean() + intercept)
        # Only interpret high-agreement abstract-length samples. Scores on
        # longer inputs are descriptive averages, not document classifications.
        if count > 1:
            status = "long text / experimental"
        elif combined >= cutoff and min(mlp, cnn) >= 0.5:
            status = "strong match to generated examples"
        elif combined <= 0.1 and max(mlp, cnn) < 0.5:
            status = "weak match to generated examples"
        else:
            status = "inconclusive"
        return Score(mlp, cnn, combined, count, status)


@lru_cache(maxsize=1)
def default_scorer():
    return AbstractScorer()
