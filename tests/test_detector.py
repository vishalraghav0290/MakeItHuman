"""Regression cases for local phrase coverage and prose accounting."""

import unittest

from src.detector import AcademicAIDetector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = AcademicAIDetector()

    def test_single_sentence_does_not_invent_cadence_or_authorship_evidence(self):
        text = "The samples were weighed in the lab on the morning after the rain."
        metrics = self.detector.score_text(text)
        self.assertTrue(metrics.has_prose)
        self.assertEqual((metrics.sentence_count, metrics.word_count), (1, 13))
        self.assertEqual(metrics.matched_word_count, 0)
        self.assertEqual(metrics.style_score, 0.0)
        self.assertEqual(metrics.burstiness, 0.0)
        self.assertEqual(metrics.syntactic_symmetry, 0.0)
        self.assertEqual(metrics.lexical_diversity, 76.92)

    def test_all_excluded_and_empty_remain_unscored(self):
        headings = ["Abstract", "Table of Contents", "Section 2", "References", "List of Tables"]
        for blocks in ([], headings):
            with self.subTest(blocks=blocks):
                metrics = self.detector.score_document(blocks)
                self.assertFalse(metrics.has_prose)
                self.assertEqual((metrics.word_count, metrics.sentence_count), (0, 0))
                self.assertEqual(metrics.analyzed_block_count, 0)
                self.assertEqual(metrics.excluded_block_count, len(blocks))
                self.assertEqual(metrics.lexical_diversity, 0.0)

    def test_coverage_counts_longest_match_once_and_deduplicates_evidence(self):
        text = "We used a holistic approach, a HOLISTIC approach, and a robust estimator."
        metrics = self.detector.score_text(text)
        self.assertEqual(metrics.word_count, 12)
        self.assertEqual(metrics.matched_word_count, 5)
        self.assertEqual(metrics.style_score, 41.7)
        self.assertEqual(metrics.flagged_phrases, ["holistic approach", "robust"])
        self.assertEqual(metrics.ai_probability, metrics.style_score)
        self.assertEqual(self.detector.analyze(text)["score"], 0.42)

    def test_excluded_blocks_never_change_score(self):
        text = "We found no difference."
        metrics = self.detector.score_document(["References", text, ""])
        self.assertTrue(metrics.has_prose)
        self.assertEqual(metrics.analyzed_block_count, 1)
        self.assertEqual(metrics.excluded_block_count, 2)
        self.assertEqual(metrics.word_count, 4)
        self.assertEqual(metrics.style_score, self.detector.score_text(text).style_score)

    def test_document_aggregation_is_independent_of_punctuated_block_grouping(self):
        first = "We recorded the stable temperature and sealed both sample containers."
        second = "We adopted a holistic approach."
        sentences = [first] * 20 + [second] * 8
        variants = [sentences, [" ".join(sentences)], [" ".join(sentences[:21])] + sentences[21:]]
        for blocks in variants:
            with self.subTest(block_count=len(blocks)):
                metrics = self.detector.score_document(blocks)
                self.assertEqual(metrics.word_count, 240)
                self.assertEqual(metrics.matched_word_count, 16)
                self.assertEqual(metrics.style_score, 6.7)
                self.assertEqual(metrics.sentence_count, 28)
                self.assertEqual(metrics.analyzed_block_count, len(blocks))

    def test_matching_respects_whole_tokens_and_line_wraps(self):
        metrics = self.detector.score_text("We used a robust-looking model in order\nto measure noise.")
        self.assertEqual(metrics.flagged_phrases, ["in order to"])
        self.assertEqual(metrics.matched_word_count, 3)
        self.assertEqual(metrics.word_count, 10)

    def test_phrase_cannot_bridge_paragraphs(self):
        blocks = ["We sorted the ten entries and put all the results in order",
                  "To check the last row, we repeated the calculation."]
        self.assertEqual(self.detector.score_document(blocks).matched_word_count, 0)


if __name__ == "__main__":
    unittest.main()
