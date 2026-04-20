import unittest

from snr_estimation.metrics import (
    bin_accuracy,
    evaluate_predictions,
    recall_clean_detection,
    spearman_rho,
    threshold_f1,
)


class MetricsTest(unittest.TestCase):
    def test_spearman_rho_matches_perfect_order(self) -> None:
        self.assertAlmostEqual(spearman_rho([0, 5, 10, 20], [1, 6, 11, 21]), 1.0)

    def test_bin_accuracy(self) -> None:
        score = bin_accuracy([0, 2, 8, 25], [1, 7, 9, 23], bins=(0, 5, 20))
        self.assertAlmostEqual(score, 0.75)

    def test_threshold_f1(self) -> None:
        score = threshold_f1([0, 2, 8, 25], [1, 7, 3, 30], threshold=5.0)
        self.assertGreater(score, 0.45)

    def test_recall_clean_detection(self) -> None:
        score = recall_clean_detection([0, 22, 25], [10, 21, 18], clean_threshold=20)
        self.assertAlmostEqual(score, 0.5)

    def test_evaluation_summary(self) -> None:
        summary = evaluate_predictions([0, 5, 10, 25], [1, 3, 11, 20])
        self.assertGreater(summary.spearman_rho, 0.9)
        self.assertIn(">=20.0", summary.snr_distribution)


if __name__ == "__main__":
    unittest.main()
