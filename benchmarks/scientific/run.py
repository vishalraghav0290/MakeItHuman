"""Independent TF-IDF benchmark on paired SciHRA scientific abstracts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.detector import AcademicAIDetector
from src.humanizer import AcademicHumanizer

SHA256 = "26b4abb5ffd35293e66aa4d27222b5c7ad7299e5982ed05b05a6992b9b578ae5"
SEED = 290
TEST_PAPERS = 300


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pairs(path):
    if file_hash(path) != SHA256:
        raise ValueError("Dataset SHA-256 differs from the pinned SciHRA release.")
    csv.field_size_limit(1 << 24)
    seen_ids = set()
    seen_text = set()
    papers = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            paper_id = row["article_id"].strip().casefold()
            texts = (row["hgt"].strip(), row["agt"].strip())
            normalized = {" ".join(text.casefold().split()) for text in texts}
            if (not paper_id or paper_id in seen_ids or "" in normalized
                    or len(normalized) < 2 or seen_text.intersection(normalized)):
                continue
            seen_ids.add(paper_id)
            seen_text.update(normalized)
            papers.append((paper_id, texts))

    def split_order(paper):
        return hashlib.sha256(f"{SEED}:{paper[0]}".encode()).digest()

    papers.sort(key=split_order)
    return papers[TEST_PAPERS:], papers[:TEST_PAPERS]


def evaluate(papers, test):
    train_text = [text for _, pair in papers for text in pair]
    classifier = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True),
        LogisticRegression(solver="liblinear", C=1.0, random_state=SEED, max_iter=500),
    )
    classifier.fit(train_text, [0, 1] * len(papers))
    engine = AcademicHumanizer(detector=AcademicAIDetector())
    report = {"sklearn": sklearn.__version__, "train_papers": len(papers),
              "test_papers": len(test), "dataset_sha256": SHA256, "seed": SEED}
    scores = []
    correct_before = 0
    correct_after = 0
    for label, name in enumerate(("human", "gpt4o")):
        original = [pair[label] for _, pair in test]
        rewritten = [engine.humanize(text) for text in original]
        before = classifier.predict_proba(original)[:, 1]
        after = classifier.predict_proba(rewritten)[:, 1]
        marked_before = before >= 0.5
        marked_after = after >= 0.5
        changed = [a != b for a, b in zip(original, rewritten)]
        scores.extend(before)
        correct_before += int((marked_before == label).sum())
        correct_after += int((marked_after == label).sum())
        deltas = (after - before) * 100
        report[name] = {
            "n": len(test),
            "text_changed": sum(changed),
            "flagged_before": int(marked_before.sum()),
            "flagged_after": int(marked_after.sum()),
            "became_flagged": int((~marked_before & marked_after).sum()),
            "became_unflagged": int((marked_before & ~marked_after).sum()),
            "mean_model_score_change_pp": round(float(deltas.mean()), 4),
            "mean_change_among_edited_pp": (
                round(float(deltas[changed].mean()), 4) if any(changed) else None
            ),
        }
    labels = [0] * len(test) + [1] * len(test)
    report["accuracy_before"] = round(correct_before / len(labels), 5)
    report["accuracy_after"] = round(correct_after / len(labels), 5)
    report["auc_before"] = round(float(roc_auc_score(labels, scores)), 5)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Pinned scihra_detect.csv (see README)")
    args = parser.parse_args()
    print(json.dumps(evaluate(*load_pairs(args.dataset)), indent=2))
