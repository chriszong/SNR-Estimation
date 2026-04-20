import unittest

import numpy as np

from snr_estimation.estimators import HybridSNREstimator
from snr_estimation.metrics import spearman_rho
from snr_estimation.routing import CLEAN, NEEDS_ENHANCEMENT, REJECT, REVIEW, route_snr


def build_speech_like_signal(sample_rate: int, duration_sec: float = 3.0) -> np.ndarray:
    t = np.arange(int(sample_rate * duration_sec), dtype=np.float64) / sample_rate
    carrier = (
        0.65 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 540.0 * t)
    )
    gate = (np.sin(2.0 * np.pi * 2.2 * t) > -0.15).astype(np.float64)
    envelope = gate * (0.55 + 0.45 * np.sin(2.0 * np.pi * 0.8 * t) ** 2)
    signal = carrier * envelope
    signal /= np.sqrt(np.mean(signal**2) + 1e-10)
    return 0.1 * signal


def mix_at_snr(clean: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, clean.shape[0])
    clean_rms = np.sqrt(np.mean(clean**2) + 1e-10)
    noise_rms = np.sqrt(np.mean(noise**2) + 1e-10)
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    noise = noise * (target_noise_rms / noise_rms)
    return clean + noise


class EstimatorTest(unittest.TestCase):
    def test_route_boundaries(self) -> None:
        self.assertEqual(route_snr(-1.0), REJECT)
        self.assertEqual(route_snr(0.0), REVIEW)
        self.assertEqual(route_snr(7.0), NEEDS_ENHANCEMENT)
        self.assertEqual(route_snr(21.0), CLEAN)

    def test_estimator_preserves_order_on_synthetic_mixtures(self) -> None:
        estimator = HybridSNREstimator()
        sample_rate = 16000
        clean = build_speech_like_signal(sample_rate)
        true_snrs = [-5.0, 0.0, 5.0, 10.0, 20.0]
        predicted = []

        for index, true_snr in enumerate(true_snrs):
            noisy = mix_at_snr(clean, true_snr, seed=index)
            result = estimator.estimate(noisy, sample_rate=sample_rate)
            predicted.append(result.snr_db)

        self.assertGreaterEqual(spearman_rho(true_snrs, predicted), 0.8)
        self.assertLess(predicted[0], predicted[-1])

    def test_estimator_returns_frame_sequence(self) -> None:
        estimator = HybridSNREstimator()
        sample_rate = 16000
        clean = build_speech_like_signal(sample_rate)
        noisy = mix_at_snr(clean, 10.0, seed=7)
        result = estimator.estimate(noisy, sample_rate=sample_rate, return_frames=True)
        self.assertIsNotNone(result.frame_snr_db)
        self.assertGreater(result.frame_snr_db.size, 10)
        self.assertTrue(np.all(np.isfinite(result.frame_snr_db)))


if __name__ == "__main__":
    unittest.main()
