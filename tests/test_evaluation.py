import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.evaluation import evaluate_cases


class Detector:
    def score_document(self, blocks):
        return SimpleNamespace(has_prose=len(" ".join(blocks).split()) > 1, style_score=0.0)


class Rewriter:
    def humanize(self, text):
        return text.replace("4.0", "5.0")


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.case = {"id": "paper", "source": 'Result: 4.0 [12].\n\nThey wrote “none.”'}
        self.cases = self.write("cases.jsonl", [self.case, {"id": "heading", "source": "Methods"}])

    def write(self, name, rows):
        path = Path(self.tmp.name) / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def run_report(self, external=None):
        return evaluate_cases(self.cases, external, detector=Detector(), rewriter=Rewriter())

    def observation(self, stage, text, value, **fields):
        return dict({"id": "paper", "stage": stage, "detector": "Fixture", "version": "v1",
                     "metric": "example", "scale": "percent", "value": value,
                     "report_ref": "synthetic-fixture", "sha256": hashlib.sha256(text.encode()).hexdigest()},
                    **fields)

    def test_local_score_eligibility_and_marker_changes(self):
        report = self.run_report()
        self.assertEqual(report["local_style_points"]["paired_cases"], 1)
        self.assertEqual(report["local_style_points"]["paired_rewrite_mean"], 0)
        self.assertIsNone(report["cases"][1]["source"]["style_points"])
        self.assertEqual(report["cases"][0]["rewrite"]["text"], self.case["source"].replace("4.0", "5.0"))
        self.assertEqual(report["cases"][0]["marker_changes"], {"numbers": {"removed": ["4.0"], "added": ["5.0"]}})
        self.assertEqual(report["external_scores"], [])

    def test_saved_drafts_preserve_hashes_and_source_only_generation(self):
        pair = {"id": "paper", "source": self.case["source"], "rewrite": "Redacted: 4.0."}
        self.cases = self.write("cases.jsonl", [pair])
        draft = self.run_report()["cases"][0]
        self.assertEqual(draft["rewrite_origin"], "supplied")
        self.assertEqual(draft["rewrite"]["text"], pair["rewrite"])
        self.assertEqual(draft["marker_changes"]["citations"]["removed"], ["[12]"])
        self.assertEqual(draft["marker_changes"]["quotations"]["removed"], ["“none.”"])

    def test_paired_denominators_missing_values_and_distinct_detectors(self):
        source = self.case["source"]
        rewrite = source.replace("4.0", "5.0")
        rows = [
            self.observation("source", source, 80),
            self.observation("rewrite", rewrite, 0),
            self.observation("source", "Methods", 10, id="heading"),
            self.observation("rewrite", "Methods", None, id="heading"),
            self.observation("rewrite", rewrite, 0.5, detector="Other", scale="fraction"),
        ]
        report = self.run_report(self.write("scores.jsonl", rows))
        first, other = report["external_scores"]
        self.assertEqual((first["source_scored"], first["rewrite_scored"], first["paired_cases"]), (2, 1, 1))
        self.assertEqual(first["paired_mean_change"], -80)
        self.assertEqual(other["paired_cases"], 0)
        self.assertIsNone(other["paired_mean_change"])

    def test_stale_duplicate_or_invalid_external_values_fail(self):
        row = self.observation("source", self.case["source"], 12)
        for rows in ([row, row], [dict(row, sha256="bad")], [dict(row, id="unknown")],
                     [dict(row, value=True)], [dict(row, value=-1)], [dict(row, value=float("nan"))],
                     [dict(row, scale="fraction")], [dict(row, report_ref="")]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    self.run_report(self.write("scores.jsonl", rows))


if __name__ == "__main__":
    unittest.main()
