"""Replay a fixed, topic-paired comparison against an independently trained detector."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
XML_SHA = "fb18be94e01717caa8efb19fffe294650f542f7bb93ed4f492d575f837f02d72"
WEIGHTS_SHA = "219d37a3d815a969e92664a9f2b2101cb754a1e1e0ce2ace81a0c3cdb149ff7c"
TOKENIZER_SHA = "fac96121c0f9c36533e15c1ed9ebd3fe6e37a869247617866ca6a8df40e48e43"


def verify(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 digest for {path}")


def cases(xml_path, engine):
    # Select the implementation in a fresh process so the old and new engines
    # can both be replayed with the identical modern ONNX comparator.
    sys.path.insert(0, str(engine.resolve()))
    from src.detector import AcademicAIDetector
    from src.humanizer import AcademicHumanizer

    verify(xml_path, XML_SHA)
    volume = ET.parse(xml_path).getroot().find("volume[@id='1']")
    generated = (HERE / "generated.txt").read_text(encoding="utf-8").strip().split("\n\n")
    if len(generated) != 6:
        raise ValueError("Expected six fixed generated samples.")
    rewriter = AcademicHumanizer(AcademicAIDetector())
    for n, synthetic in enumerate(generated, start=1):
        paper_id = f"P18-1{n:03}"
        abstract = volume.find(f"paper[@id='{n}']/abstract")
        historical = "".join(abstract.itertext())
        for label, source in (("historical", historical), ("generated", synthetic)):
            result = rewriter.humanize_paragraph(source)
            row = {
                "id": f"{paper_id}-{label}", "label": label, "source": source,
                "rewrite": result.humanized_text, "local_before": result.before_metrics.ai_probability,
                "local_after": result.after_metrics.ai_probability,
            }
            print(json.dumps(row, ensure_ascii=False))


def compare(pairs, model_dir):
    sys.path.insert(0, str(ROOT))
    from src.model_score import score_hc3

    verify(model_dir / "onnx" / "model_quantized.onnx", WEIGHTS_SHA)
    verify(model_dir / "tokenizer.json", TOKENIZER_SHA)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("id", "label", "source_words", "changed", "local_before", "local_after",
                     "hc3_source", "hc3_rewrite"))
    for line in pairs.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source, rewrite = row["source"], row["rewrite"]
        original, windows = score_hc3(source, model_dir)
        changed = source != rewrite
        after, after_windows = score_hc3(rewrite, model_dir) if changed else (original, windows)
        if windows != 1 or after_windows != 1:
            raise ValueError(f"Expected one model window for each draft in {row['id']}")
        writer.writerow((row["id"], row["label"], len(source.split()), int(changed),
                         row["local_before"], row["local_after"], f"{original:.6f}", f"{after:.6f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    drafts = actions.add_parser("cases", help="Emit source/rewrite JSONL for a particular engine")
    drafts.add_argument("xml", type=Path)
    drafts.add_argument("--engine", type=Path, default=ROOT, help="Path to a repository checkout")
    scores = actions.add_parser("compare", help="Score the exact source and rewrite, emit CSV")
    scores.add_argument("pairs", type=Path)
    scores.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    if args.action == "cases":
        cases(args.xml, args.engine)
    else:
        compare(args.pairs, args.model_dir)


if __name__ == "__main__":
    main()
