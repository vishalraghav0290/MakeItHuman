"""Compare frozen detectors on untouched source pairs and their actual edits."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from benchmarks.neural.corpora import datasets, SEED, text_key
from src.detector import AcademicAIDetector
from src.evaluation import _integrity
from src.humanizer import AcademicHumanizer
from src.neural import AbstractScorer, WEIGHTS


def metrics(y, scores):
    pred = scores >= 0.5
    return {
        "accuracy": round(float((pred == y).mean()), 5),
        "auc": round(float(roc_auc_score(y, scores)), 5),
        "false_positives": int(pred[::2].sum()),
        "false_negatives": int((~pred[1::2]).sum()),
    }


def assert_disjoint(train, valid, test):
    def keys(pairs):
        return {text_key(t) for pair in pairs for t in pair}
    a, b = keys(train), keys(valid)
    if a & b or any((a | b) & keys(pairs) for pairs in test.values()):
        raise ValueError("A normalized training or validation sample is reused")


def run(folder, hc3=None, weights=WEIGHTS, mixed=False):
    train, valid, tests = datasets(folder, mixed)
    assert_disjoint(train, valid, tests)
    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True),
        LogisticRegression(solver="liblinear", C=1.0, random_state=SEED, max_iter=500),
    )
    baseline.fit([t for p in train for t in p], [0, 1] * len(train))
    model = AbstractScorer(weights)
    editor = AcademicHumanizer(AcademicAIDetector())
    score = lru_cache(maxsize=8192)(model.score)
    report = {"train_pairs": len(train), "validation_pairs": len(valid), "sets": {}}
    for name, pairs in tests.items():
        texts, changed, before, after = [], [], [], []
        dropped = 0
        markers = 0
        for pair in pairs:
            edits = [editor.humanize(t) for t in pair]
            a, b = list(map(score, pair)), list(map(score, edits))
            if None in a or None in b:
                dropped += 1
                continue
            before.extend(a)
            after.extend(b)
            texts.extend(pair)
            for source, edit in zip(pair, edits):
                changed.append(source != edit)
                markers += bool(_integrity(source, edit))
        n = len(texts) // 2
        y = np.array([0, 1] * n)
        result = {"pairs": n, "excluded_pairs": dropped,
                  "human_edits": sum(changed[::2]), "machine_edits": sum(changed[1::2]),
                  "marker_changes": markers}
        for stage, scores in (("original", before), ("edited", after)):
            pred = np.array([s.combined for s in scores])
            strong = np.array([s.assessment.startswith("strong") for s in scores])
            result[stage] = {"strong_human": int(strong[::2].sum()),
                             "strong_machine": int(strong[1::2].sum()),
                             "inconclusive": sum(s.assessment == "inconclusive" for s in scores),
                             "long_texts": sum(s.windows > 1 for s in scores),
                             "mean_machine_score": round(float(pred[1::2].mean()), 5)}
            # Human-assisted text has mixed provenance. It is not a binary ground truth.
            if not name.startswith("AI-Assisted"):
                result[stage]["combined"] = metrics(y, pred)
        if not name.startswith("AI-Assisted"):
            result["tfidf"] = metrics(y, baseline.predict_proba(texts)[:, 1])
            for key in ("mlp", "cnn"):
                result[key] = metrics(y, np.array([getattr(s, key) for s in before]))
            if hc3 and name.startswith("acl_"):
                from src.model_score import score_hc3
                from benchmarks.independent.replay import verify, TOKENIZER_SHA, WEIGHTS_SHA
                verify(hc3 / "tokenizer.json", TOKENIZER_SHA)
                verify(hc3 / "onnx/model_quantized.onnx", WEIGHTS_SHA)
                result["hc3"] = metrics(y, np.array([score_hc3(t, hc3)[0] for t in texts]))
        report["sets"][name] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hc3", type=Path, help="Compare HC3 on ACL pairs only")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    if args.mixed and args.weights == WEIGHTS:
        parser.error("Pass --weights with the mixed model you trained.")
    print(json.dumps(run(args.folder, args.hc3, args.weights, args.mixed), indent=2, allow_nan=False))
