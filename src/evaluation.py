"""Evaluate local drafts and optionally match saved independent detector reports."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from src.detector import AcademicAIDetector
from src.humanizer import AcademicHumanizer


# Surface checks flag changes worth reviewing. They cannot check meaning or attribution.
MARKERS = {
    "numbers": re.compile(r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+−-]?\d+)?(?:\s?%|‰)?"),
    "citations": re.compile(r"\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]|\([^()\n]*\b(?:19|20)\d{2}[a-z]?\b[^()\n]*\)"),
    "quotations": re.compile(r'"[^"\n]+"|“[^”\n]+”'),
}
STAGES = ("source", "rewrite")


def _rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def _string(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{row.get('id', 'row')}: expected nonempty string for {key}")
    return value


def _draft(text, detector):
    blocks = re.split(r"\n\s*\n", text)
    metrics = detector.score_document(blocks)
    return {
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "style_points": metrics.style_score if metrics.has_prose else None,
    }


def _rewritten(source, rewriter):
    # Retain blank-line separators so a text hash identifies the actual output.
    parts = re.split(r"(\n\s*\n)", source)
    return "".join(rewriter.humanize(part) if i % 2 == 0 and part.strip() else part
                   for i, part in enumerate(parts))


def _integrity(source, rewrite):
    result = {}
    for kind, pattern in MARKERS.items():
        before, after = (Counter(pattern.findall(text)) for text in (source, rewrite))
        if before != after:
            result[kind] = {"removed": sorted((before - after).elements()),
                            "added": sorted((after - before).elements())}
    return result


def _summary(pairs):
    # A change can only be computed when the same detector scored both drafts.
    complete = [(a, b) for a, b in pairs if a is not None and b is not None]
    return {
        "total_cases": len(pairs),
        "source_scored": sum(a is not None for a, _ in pairs),
        "rewrite_scored": sum(b is not None for _, b in pairs),
        "paired_cases": len(complete),
        "paired_source_mean": round(mean(a for a, _ in complete), 3) if complete else None,
        "paired_rewrite_mean": round(mean(b for _, b in complete), 3) if complete else None,
        "paired_mean_change": round(mean(b - a for a, b in complete), 3) if complete else None,
    }


def _external(path, cases):
    groups = defaultdict(dict)
    for row in _rows(path):
        case_id = _string(row, "id")
        stage = _string(row, "stage")
        if case_id not in cases or stage not in STAGES:
            raise ValueError(f"{case_id}: unknown case or stage {stage}")
        digest = _string(row, "sha256")
        if cases[case_id][stage]["sha256"] != digest:
            raise ValueError(f"{case_id}/{stage}: text does not match supplied sha256")
        key = tuple(_string(row, name) for name in ("detector", "version", "metric", "scale"))
        if key[-1] not in ("percent", "fraction"):
            raise ValueError(f"{case_id}/{stage}: scale must be percent or fraction")
        if (case_id, stage) in groups[key]:
            raise ValueError(f"{case_id}/{stage}: duplicate external observation for {key}")
        if "value" not in row:
            raise ValueError(f"{case_id}/{stage}: supply value or null for an unavailable score")
        value = row["value"]
        upper = 100 if key[-1] == "percent" else 1
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= upper):
            raise ValueError(f"{case_id}/{stage}: value must be finite and within [0, {upper}]")
        report_ref = _string(row, "report_ref")
        groups[key][case_id, stage] = value
        cases[case_id][stage]["external"].append({
            "detector": key[0], "version": key[1], "metric": key[2], "scale": key[3],
            "value": value, "report_ref": report_ref,
        })
    result = []
    for (detector, version, metric, scale), group in sorted(groups.items()):
        pairs = [(group.get((case_id, "source")), group.get((case_id, "rewrite")))
                 for case_id in cases]
        result.append({"detector": detector, "version": version, "metric": metric,
                       "scale": scale, **_summary(pairs)})
    return result


def evaluate_cases(cases_path, external_path=None, *, detector=None, rewriter=None):
    """Analyze provided pairs or run the local rewriter on source-only cases."""
    if detector is None:
        detector = AcademicAIDetector()
    cases = {}
    for row in _rows(cases_path):
        case_id = _string(row, "id")
        if case_id in cases:
            raise ValueError(f"{case_id}: duplicate case")
        source = _string(row, "source")
        if "rewrite" in row:
            rewrite = _string(row, "rewrite")
            origin = "supplied"
        else:
            if rewriter is None:
                rewriter = AcademicHumanizer(detector)
            rewrite = _rewritten(source, rewriter)
            origin = "local"
        before = _draft(source, detector)
        after = _draft(rewrite, detector)
        cases[case_id] = {
            "id": case_id, "rewrite_origin": origin,
            "source": {**before, "external": []}, "rewrite": {**after, "external": []},
            "changed": source != rewrite, "marker_changes": _integrity(source, rewrite),
        }
    if not cases:
        raise ValueError("expected at least one case")
    external = _external(external_path, cases) if external_path is not None else []
    local = _summary([(c["source"]["style_points"], c["rewrite"]["style_points"])
                      for c in cases.values()])
    return {
        "cases": list(cases.values()), "local_style_points": local,
        "changed_cases": sum(c["changed"] for c in cases.values()),
        "cases_with_marker_changes": sum(bool(c["marker_changes"]) for c in cases.values()),
        "external_scores": external,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSON Lines file with id, source and optional rewrite")
    parser.add_argument("--external", type=Path, help="Optional JSON Lines file of saved scores")
    args = parser.parse_args()
    try:
        report = evaluate_cases(args.cases, args.external)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
