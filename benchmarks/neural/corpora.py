"""Inputs for the English abstract experiments. No document text is downloaded at inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET

from benchmarks.scientific.run import load_pairs

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
SEED = 290


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != SOURCES[path.name]["sha256"]:
        raise ValueError(f"Wrong file digest for {path}")


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in SOURCES.items():
        path = folder / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                target = Path(tmp) / name
                with urllib.request.urlopen(spec["url"], timeout=180) as stream, target.open("wb") as out:
                    shutil.copyfileobj(stream, out)
                verify(target)
                target.replace(path)
        verify(path)


def text_key(text):
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.casefold())).encode()).digest()


def paired(rows):
    return [(human, generated) for _, (human, generated) in rows]


def datasets(folder, mixed=False):
    for name in SOURCES:
        if not name.endswith(".pdf"):
            verify(folder / name)
    # Keep each publication together. External sets are never used to fit parameters.
    with (folder / "abstracts.csv").open(encoding="utf-8-sig", newline="") as f:
        external = [r for r in csv.DictReader(f) if r["Abstract"].strip()]
    variants = {v: [(r["Abstract"], r[v]) for r in external] for v in (
        "AI-Generated ChatGPT", "AI-Generated Gemini", "AI-Assisted ChatGPT", "AI-Assisted Gemini")}
    volume = ET.parse(folder / "P18.xml").getroot().find("volume[@id='1']")
    original = ["".join(volume.find(f"paper[@id='{i}']/abstract").itertext()) for i in range(1, 19)]
    old = (HERE.parent / "independent/generated.txt").read_text(encoding="utf8").strip().split("\n\n")
    new = (HERE / "new_samples.txt").read_text(encoding="utf8").strip().split("\n\n")
    if len(old) != 6 or len(new) != 12:
        raise ValueError("Expected 6 earlier and 12 new generated samples")
    variants["acl_earlier"] = list(zip(original[:6], old))
    variants["acl_new"] = list(zip(original[6:], new))

    def rows(filename):
        with (folder / filename).open(encoding="utf-8") as f:
            yield from map(json.loads, f)

    # PeerRead contains multiple reviews per submission. Pick the first nonempty pair.
    reviews = []
    submissions = set()
    for row in rows("peerread_chatgpt.jsonl"):
        key = (row["source"], str(row["source_ID"]))
        left, right = (next((t for t in row[k] if t.strip()), "")
                       for k in ("human_text", "machine_text"))
        if key not in submissions and left and right:
            reviews.append((left, right))
            submissions.add(key)
    variants["peer_reviews"] = reviews

    seen = {text_key(t) for pairs in variants.values() for pair in pairs for t in pair}
    def unique(texts):
        keys = {text_key(t) for t in texts}
        if len(keys) != len(texts) or seen.intersection(keys) or not all(t.strip() for t in texts):
            return False
        seen.update(keys)
        return True

    pool, test = load_pairs(folder / "scihra_detect.csv")
    variants["scihra"] = [p for p in paired(test) if unique(p)]
    scihra = [p for p in paired(pool) if unique(p)]
    # Split by publication across generators, never by abstract variant.
    davinci = {str(r["source_ID"]): r for r in rows("arxiv_davinci.jsonl")}
    arxiv = []
    papers = set()
    for row in rows("arxiv_chatGPT.jsonl"):
        key = str(row["source_ID"])
        other = davinci[key]
        if text_key(row["human_text"]) != text_key(other["human_text"]):
            raise ValueError("Mismatched arXiv paper " + key)
        triple = row["human_text"], row["machine_text"], other["machine_text"]
        if key not in papers and unique(triple):
            arxiv.append(triple)
            papers.add(key)
    random.Random(SEED).shuffle(arxiv)
    variants["arxiv"] = [(a, b) for a, b, _ in arxiv[:300]]
    variants["arxiv_davinci"] = [(a, c) for a, _, c in arxiv[:300]]
    # Use the same additional test generator in both experiments.
    cohere = {text_key(r["human_text"]): r["machine_text"] for r in rows("arxiv_cohere.jsonl")}
    variants["arxiv_cohere"] = [(a, cohere[text_key(a)]) for a, _, _ in arxiv[:300]
                                if text_key(a) in cohere and unique([cohere[text_key(a)]])]

    def select(papers):
        # Alternate generators without repeating the human control.
        return [(a, b if not mixed or i % 2 == 0 else c) for i, (a, b, c) in enumerate(papers)]

    valid = scihra[:300] + select(arxiv[300:600])
    train = scihra[300:] + select(arxiv[600:])
    return train, valid, variants


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    download(args.folder)
    train, valid, tests = datasets(args.folder)
    print("train", len(train), "validation", len(valid), {k: len(v) for k, v in tests.items()})
