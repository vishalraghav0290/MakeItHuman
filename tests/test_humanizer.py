from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

from src.detector import AcademicAIDetector
from src.humanizer import AcademicHumanizer, TextHumanizer


class RewriteTests(unittest.TestCase):
    def setUp(self):
        self.detector = AcademicAIDetector()
        self.rewriter = AcademicHumanizer(self.detector)

    def test_preserves_scientific_claims_and_leaves_clear_prose_alone(self):
        samples = (
            "The results indicate that neither treatment significantly reduced the median latency (p = 0.08) [12].",
            "The system is designed to provide a robust interface for the two observers.",
            "The samples are stored by trained technicians.",
            "The field notes describe an interview. The student did not give a reason. The team closed the file.",
        )
        for passage in samples:
            with self.subTest(passage=passage):
                result = self.rewriter.humanize_paragraph(passage)
                self.assertEqual(result.humanized_text, passage)
                self.assertFalse(result.modified)
                self.assertEqual(result.iterations_used, 0)

    def test_edits_plain_prose_without_moving_or_changing_evidence(self):
        text = (
            'In order to evaluate the calibration, we utilized 20.5 mg (p ≤ 0.03) [2, 4–7].\n'
            'The form said “In order to explain the change”; participants may not agree.'
        )
        expected = text.replace("In order to evaluate", "To evaluate").replace("we utilized", "we used")
        observed = []
        result = self.rewriter.humanize_paragraph(text, lambda i, m: observed.append((i, m.text)))
        self.assertEqual(result.humanized_text, expected)
        self.assertTrue(result.modified)
        self.assertEqual(observed, [(1, expected)])
        self.assertEqual(result.after_metrics, self.detector.score_text(expected))

    def test_literals_citations_and_identifiers_keep_exact_bytes(self):
        literals = [
            "'in order to test'", '"in order to test"', "‘the team’s decision to utilize’",
            "(title (draft): in order to test)", "[utilize 2020]", "$x_{utilize} = 2$",
            "`utilize`", "{utilize}", "10.1234/utilize", "https://example.org/utilize",
            "to_utilize", "non-utilize", "IN ORDER TO", "In Order To", "__LOCK_0__",
            "Lab’s-utilize", "Utilize_v2", "utilize@example.org", "utilize.py",
            "utilize()+utilize(data)", "args.utilize", "ID=utilize", "bin/utilize",
            r"\utilize", r"\(x = utilize + y\)", r"\[utilize + x\]",
        ]
        source = "We utilize the following labels exactly as printed: " + "; ".join(literals) + "."
        self.assertEqual(self.rewriter.humanize(source), source.replace("We utilize", "We use"))

    def test_rewrite_does_not_change_the_claim_or_negation(self):
        text = "Despite the fact that we made use of 30 samples, we did not utilise the third batch [5]."
        expected = "Although we used 30 samples, we did not use the third batch [5]."
        self.assertEqual(self.rewriter.humanize(text), expected)
        self.assertEqual(self.rewriter.humanize(expected), expected)

    def test_citation_entries_and_incomplete_quotes(self):
        for source in (
            '[14] Smith and Turner (2019). In order to assess the model.',
            'Smith, A. (1990). We utilize every reading. Field Notes.',
            'The last field entry opened with “In order to measure the angle',
        ):
            with self.subTest(source=source):
                self.assertEqual(self.rewriter.humanize(source), source)

    def test_zero_budget_and_legacy_entrypoint(self):
        h = TextHumanizer(self.detector, max_loops=0)
        text = "We utilize the clock to estimate the duration of the experiment."
        self.assertEqual(h.humanize(text), text)
        self.assertEqual(h.humanize_paragraph(text).iterations_used, 0)
        self.assertEqual(self.rewriter.humanize("Methods"), "Methods")

    def test_rejects_worse_score_and_retries_a_safe_subset(self):
        text = "We utilize the notes in order to compare the observations."
        class ControlledScorer(AcademicAIDetector):
            def score_text(self, sample):
                metrics = super().score_text(sample)
                # First candidate worsens, then the first standalone edit improves.
                value = 90 if "in order to" not in sample else (50 if sample == text else 10)
                return replace(metrics, ai_probability=value)
        scorer = ControlledScorer()
        failed = AcademicHumanizer(scorer, max_loops=1).humanize_paragraph(text)
        self.assertFalse(failed.modified)
        self.assertEqual(failed.humanized_text, text)
        result = AcademicHumanizer(scorer).humanize_paragraph(text)
        self.assertEqual(result.iterations_used, 2)
        self.assertEqual(result.humanized_text, text.replace("utilize", "use"))
        self.assertEqual(result.after_metrics.style_score, 10)

    def test_reproducible_when_handlers_share_one_rewriter(self):
        source = "We utilize a second recorder in order to check the timestamps from both cameras."
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(set(pool.map(self.rewriter.humanize, [source] * 24)), {
                "We use a second recorder to check the timestamps from both cameras."
            })
