"""Check fixed editorial expectations, including text that must be left alone."""
import json
from pathlib import Path

from src.detector import AcademicAIDetector
from src.evaluation import _integrity
from src.humanizer import AcademicHumanizer


def check():
    engine = AcademicHumanizer(AcademicAIDetector())
    cases = Path(__file__).with_name("edit_cases.jsonl").read_text(encoding="utf8").splitlines()
    failed = []
    markers = 0
    for index, line in enumerate(cases, 1):
        case = json.loads(line)
        actual = engine.humanize(case["source"])
        if actual != case["expected"]:
            failed.append(index)
        markers += bool(_integrity(case["source"], actual))
    return {"cases": len(cases), "exact": len(cases) - len(failed),
            "failed_lines": failed, "marker_changes": markers}


if __name__ == "__main__":
    result = check()
    print(json.dumps(result, indent=2))
    if result["failed_lines"] or result["marker_changes"]:
        raise SystemExit(1)
