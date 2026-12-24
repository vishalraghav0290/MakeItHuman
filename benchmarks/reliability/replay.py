"""Recheck the frozen fictional sample locally. No external uploads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evaluation import evaluate_cases
from src.neural import default_scorer

HERE = Path(__file__).resolve().parent


def replay(hc3=None):
    paragraph = (HERE / "sample.txt").read_text(encoding="utf8").strip()
    with TemporaryDirectory() as temp:
        cases = Path(temp) / "cases.jsonl"
        cases.write_text(json.dumps({"id": "last-bus", "source": paragraph}), encoding="utf8")
        report = evaluate_cases(cases, HERE / "observations.jsonl")
    case = report["cases"][0]
    if case["rewrite"]["text"] != (HERE / "revision.txt").read_text(encoding="utf8").strip():
        raise ValueError("The saved revision differs from the text used for the web scans")
    if hc3:
        from benchmarks.independent.replay import verify, TOKENIZER_SHA, WEIGHTS_SHA
        from src.model_score import score_hc3
        verify(hc3 / "tokenizer.json", TOKENIZER_SHA)
        verify(hc3 / "onnx/model_quantized.onnx", WEIGHTS_SHA)
    result = {"marker_changes": case["marker_changes"], "claim_checks": case["claim_checks"]}
    for stage in ("source", "rewrite"):
        text = case[stage]["text"]
        result[stage] = {
            "sha256": sha256(text.encode()).hexdigest(),
            "words": len(text.split()),
            "phrase_coverage": case[stage]["style_points"],
            "abstract_model_score": default_scorer().score(text).combined,
        }
        if hc3:
            result[stage]["hc3_score"] = score_hc3(text, hc3)[0]
    result["saved_observations"] = report["external_scores"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hc3", type=Path)
    print(json.dumps(replay(parser.parse_args().hc3), indent=2, allow_nan=False))
