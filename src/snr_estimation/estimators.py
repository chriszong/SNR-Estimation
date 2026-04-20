from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from snr_estimation.audio import load_audio
from snr_estimation.features import EPS, clamp, frame_signal, power_db, spectral_flatness
from snr_estimation.routing import RoutingConfig, route_snr


WADA_DB_VALS = np.arange(-20, 101, dtype=np.float64)
WADA_G_VALS = np.array(
    [
        0.40974774,
        0.40986926,
        0.40998566,
        0.40969089,
        0.40986186,
        0.40999006,
        0.41027138,
        0.41052627,
        0.41101024,
        0.41143264,
        0.41231718,
        0.41337272,
        0.41526426,
        0.4178192,
        0.42077252,
        0.42452799,
        0.42918886,
        0.43510373,
        0.44234195,
        0.45161485,
        0.46221153,
        0.47491647,
        0.48883809,
        0.50509236,
        0.52353709,
        0.54372088,
        0.56532427,
        0.58847532,
        0.61346212,
        0.63954496,
        0.66750818,
        0.69583724,
        0.72454762,
        0.75414799,
        0.78323148,
        0.81240985,
        0.84219775,
        0.87166406,
        0.90030504,
        0.92880418,
        0.95655449,
        0.9835349,
        1.01047155,
        1.0362095,
        1.06136425,
        1.08579312,
        1.1094819,
        1.13277995,
        1.15472826,
        1.17627308,
        1.19703503,
        1.21671694,
        1.23535898,
        1.25364313,
        1.27103891,
        1.28718029,
        1.30302865,
        1.31839527,
        1.33294817,
        1.34700935,
        1.3605727,
        1.37345513,
        1.38577122,
        1.39733504,
        1.40856397,
        1.41959619,
        1.42983624,
        1.43958467,
        1.44902176,
        1.45804831,
        1.46669568,
        1.47486938,
        1.48269965,
        1.49034339,
        1.49748214,
        1.50435106,
        1.51076426,
        1.51698915,
        1.5229097,
        1.528578,
        1.53389835,
        1.5391211,
        1.5439065,
        1.54858517,
        1.55310776,
        1.55744391,
        1.56164927,
        1.56566348,
        1.56938671,
        1.57307767,
        1.57654764,
        1.57980083,
        1.58304129,
        1.58602496,
        1.58880681,
        1.59162477,
        1.5941969,
        1.59693155,
        1.599446,
        1.60185011,
        1.60408668,
        1.60627134,
        1.60826199,
        1.61004547,
        1.61192472,
        1.61369656,
        1.61534074,
        1.61688905,
        1.61838916,
        1.61985374,
        1.62135878,
        1.62268119,
        1.62390423,
        1.62513143,
        1.62632463,
        1.6274027,
        1.62842767,
        1.62945532,
        1.6303307,
        1.63128026,
        1.63204102,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SNRConfig:
    target_sample_rate: int = 16000
    frame_ms: float = 20.0
    hop_ms: float = 10.0
    min_snr_db: float = -10.0
    max_snr_db: float = 40.0
    silence_rms: float = 1e-5
    min_duration_sec: float = 0.25
    return_debug: bool = True


@dataclass
class SNRResult:
    snr_db: float
    route: str
    confidence: float
    duration_sec: float
    sample_rate: int
    frame_snr_db: Optional[np.ndarray] = None
    debug: Dict[str, float] = field(default_factory=dict)

    def to_dict(self, include_frames: bool = False) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "sample_rate": self.sample_rate,
            "duration_sec": round(float(self.duration_sec), 6),
            "snr_db": round(float(self.snr_db), 6),
            "route": self.route,
            "confidence": round(float(self.confidence), 6),
            "debug": {key: round(float(value), 6) for key, value in self.debug.items()},
        }
        if include_frames and self.frame_snr_db is not None:
            payload["frame_snr_db"] = [round(float(value), 6) for value in self.frame_snr_db.tolist()]
        return payload


class HybridSNREstimator:
    def __init__(
        self,
        config: SNRConfig | None = None,
        routing: RoutingConfig | None = None,
    ) -> None:
        self.config = config or SNRConfig()
        self.routing = routing or RoutingConfig()

    def estimate_file(self, path: str | Path, return_frames: bool = False) -> SNRResult:
        audio, sample_rate = load_audio(path, target_sample_rate=self.config.target_sample_rate, mono=True)
        return self.estimate(audio, sample_rate=sample_rate, return_frames=return_frames)

    def estimate(self, audio: np.ndarray, sample_rate: int, return_frames: bool = False) -> SNRResult:
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim != 1:
            raise ValueError("HybridSNREstimator expects mono audio")

        duration_sec = audio.size / float(sample_rate) if sample_rate else 0.0
        centered = audio - np.mean(audio)
        rms = float(np.sqrt(np.mean(np.square(centered)) + EPS))

        if audio.size == 0 or rms <= self.config.silence_rms:
            snr_db = self.config.min_snr_db
            return SNRResult(
                snr_db=snr_db,
                route=route_snr(snr_db, self.routing),
                confidence=1.0,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                frame_snr_db=None,
                debug={"reason": -1.0},
            )

        frame_length = max(32, int(sample_rate * self.config.frame_ms / 1000.0))
        hop_length = max(16, int(sample_rate * self.config.hop_ms / 1000.0))
        frames = frame_signal(centered, frame_length=frame_length, hop_length=hop_length)

        wada_snr_db, wada_edge = self._wada_snr(centered)
        energy_snr_db, energy_confidence, speech_level_db, noise_floor_db, dynamic_range_db = self._energy_floor_snr(frames)

        final_snr_db = self._fuse_estimates(
            wada_snr_db=wada_snr_db,
            wada_edge=wada_edge,
            energy_snr_db=energy_snr_db,
            energy_confidence=energy_confidence,
        )
        final_snr_db = clamp(final_snr_db, self.config.min_snr_db, self.config.max_snr_db)

        duration_factor = clamp(duration_sec / max(self.config.min_duration_sec, 1e-6), 0.25, 1.0)
        wada_confidence = 0.3 if wada_edge else 0.7
        agreement = 1.0 - clamp(abs(wada_snr_db - energy_snr_db) / 20.0, 0.0, 1.0)
        confidence = clamp(
            duration_factor * (0.35 * wada_confidence + 0.45 * energy_confidence + 0.20 * agreement),
            0.0,
            1.0,
        )

        frame_snr_db = None
        if return_frames:
            frame_levels_db = power_db(frames)
            frame_snr_db = np.clip(frame_levels_db - noise_floor_db, self.config.min_snr_db, self.config.max_snr_db)

        debug = {}
        if self.config.return_debug:
            debug = {
                "wada_snr_db": wada_snr_db,
                "energy_snr_db": energy_snr_db,
                "energy_dynamic_range_db": dynamic_range_db,
                "noise_floor_db": noise_floor_db,
                "speech_level_db": speech_level_db,
            }

        return SNRResult(
            snr_db=final_snr_db,
            route=route_snr(final_snr_db, self.routing),
            confidence=confidence,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            frame_snr_db=frame_snr_db,
            debug=debug,
        )

    def _wada_snr(self, audio: np.ndarray) -> tuple[float, bool]:
        audio = np.asarray(audio, dtype=np.float64)
        peak = float(np.max(np.abs(audio)))
        if peak <= EPS:
            return self.config.min_snr_db, True

        norm = audio / peak
        abs_norm = np.abs(norm)
        abs_norm[abs_norm < EPS] = EPS

        statistic = float(np.log(np.mean(abs_norm)) - np.mean(np.log(abs_norm)))
        idx = int(np.searchsorted(WADA_G_VALS, statistic, side="right") - 1)

        if idx < 0:
            return float(WADA_DB_VALS[0]), True
        if idx >= len(WADA_DB_VALS) - 1:
            return float(WADA_DB_VALS[-1]), True

        left_g = WADA_G_VALS[idx]
        right_g = WADA_G_VALS[idx + 1]
        left_db = WADA_DB_VALS[idx]
        right_db = WADA_DB_VALS[idx + 1]

        if right_g == left_g:
            return float(left_db), False

        ratio = (statistic - left_g) / (right_g - left_g)
        return float(left_db + ratio * (right_db - left_db)), False

    def _energy_floor_snr(self, frames: np.ndarray) -> tuple[float, float, float, float, float]:
        energy_db = power_db(frames)
        flatness = spectral_flatness(frames)
        frame_count = energy_db.size

        q10 = float(np.quantile(energy_db, 0.10))
        q50 = float(np.quantile(energy_db, 0.50))
        q65 = float(np.quantile(energy_db, 0.65))
        q80 = float(np.quantile(energy_db, 0.80))
        q90 = float(np.quantile(energy_db, 0.90))
        dynamic_range_db = q90 - q10

        flat_q60 = float(np.quantile(flatness, 0.60))
        flat_q80 = float(np.quantile(flatness, 0.80))

        speech_mask = (energy_db >= q65) & (flatness <= flat_q60)
        if np.sum(speech_mask) < max(3, int(0.05 * frame_count)):
            speech_mask = energy_db >= q80

        noise_mask = energy_db <= q10
        noise_mask |= ((energy_db <= q50) & (flatness >= flat_q80))
        if np.sum(noise_mask) < max(3, int(0.05 * frame_count)):
            noise_mask = energy_db <= np.quantile(energy_db, 0.20)

        speech_level_db = float(np.median(energy_db[speech_mask]))
        noise_floor_db = float(np.median(energy_db[noise_mask]))
        energy_snr_db = speech_level_db - noise_floor_db

        dynamic_score = clamp(dynamic_range_db / 15.0, 0.0, 1.0)
        noise_score = clamp(float(np.mean(noise_mask)) / 0.20, 0.0, 1.0)
        speech_score = clamp(float(np.mean(speech_mask)) / 0.20, 0.0, 1.0)
        confidence = clamp(0.45 * dynamic_score + 0.30 * noise_score + 0.25 * speech_score, 0.0, 1.0)

        return energy_snr_db, confidence, speech_level_db, noise_floor_db, dynamic_range_db

    def _fuse_estimates(
        self,
        wada_snr_db: float,
        wada_edge: bool,
        energy_snr_db: float,
        energy_confidence: float,
    ) -> float:
        wada_snr_db = clamp(wada_snr_db, self.config.min_snr_db, self.config.max_snr_db)
        energy_snr_db = clamp(energy_snr_db, self.config.min_snr_db, self.config.max_snr_db)

        energy_weight = clamp(0.20 + 0.60 * energy_confidence, 0.20, 0.80)
        if wada_edge:
            energy_weight = min(0.90, energy_weight + 0.10)

        fused = (1.0 - energy_weight) * wada_snr_db + energy_weight * energy_snr_db
        disagreement = abs(wada_snr_db - energy_snr_db)
        if disagreement > 12.0:
            fused = 0.60 * fused + 0.40 * min(wada_snr_db, energy_snr_db)
        return fused
