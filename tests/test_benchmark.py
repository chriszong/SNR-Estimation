import csv
import json
import tempfile
import unittest
from pathlib import Path

import soundfile as sf

from snr_estimation.benchmark import run_benchmark
from tests.test_estimator import build_speech_like_signal, mix_at_snr


class BenchmarkTest(unittest.TestCase):
    def test_benchmark_runs_selected_algorithms_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            sample_rate = 16000
            clean = build_speech_like_signal(sample_rate)
            manifest_path = tmpdir_path / "manifest.csv"

            rows = []
            for index, snr_db in enumerate([0.0, 5.0, 15.0]):
                noisy = mix_at_snr(clean, snr_db, seed=index + 100)
                audio_path = tmpdir_path / f"sample_{index}.wav"
                sf.write(audio_path, noisy, sample_rate)
                rows.append({"path": str(audio_path), "true_snr": snr_db})

            with manifest_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["path", "true_snr"])
                writer.writeheader()
                writer.writerows(rows)

            output_dir = tmpdir_path / "benchmark_out"
            payload = run_benchmark(
                manifest_path=manifest_path,
                output_dir=output_dir,
                algorithm_ids=["wada_snr", "energy_based_snr", "dnsmos_bak"],
                workers=1,
            )

            self.assertEqual(payload["num_items"], 3)
            self.assertTrue((output_dir / "summary.csv").exists())
            self.assertTrue((output_dir / "summary.json").exists())
            self.assertTrue((output_dir / "predictions" / "wada_snr.csv").exists())
            self.assertTrue((output_dir / "predictions" / "energy_based_snr.csv").exists())

            summary_by_algorithm = {row["algorithm_id"]: row for row in payload["summaries"]}
            self.assertTrue(summary_by_algorithm["wada_snr"]["available"])
            self.assertTrue(summary_by_algorithm["energy_based_snr"]["available"])
            self.assertFalse(summary_by_algorithm["dnsmos_bak"]["available"])

            with (output_dir / "summary.json").open() as handle:
                summary_payload = json.load(handle)
            self.assertEqual(len(summary_payload["summaries"]), 3)


if __name__ == "__main__":
    unittest.main()
