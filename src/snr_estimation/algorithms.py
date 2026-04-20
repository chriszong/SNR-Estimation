from __future__ import annotations

import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from snr_estimation.audio import load_audio
from snr_estimation.estimators import HybridSNREstimator, SNRConfig, SNRResult
from snr_estimation.features import EPS, clamp, frame_signal, power_db, spectral_flatness
from snr_estimation.routing import RoutingConfig, route_snr


@dataclass(frozen=True)
class DatasetItem:
    path: str
    true_snr: Optional[float] = None
    clean_reference_path: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AlgorithmSpec:
    algorithm_id: str
    display_name: str
    implementation_mode: str
    requires_reference: bool = False
    requires_external_command: bool = False
    note: str = ""


@dataclass(frozen=True)
class Availability:
    available: bool
    reason: str = ""


@dataclass
class SignalContext:
    audio: np.ndarray
    sample_rate: int
    duration_sec: float
    frames: np.ndarray
    energy_db: np.ndarray
    flatness: np.ndarray
    spectrum: np.ndarray
    freqs: np.ndarray
    speech_band_ratio: np.ndarray


class BaseAlgorithm(ABC):
    def __init__(
        self,
        spec: AlgorithmSpec,
        config: SNRConfig | None = None,
        routing: RoutingConfig | None = None,
    ) -> None:
        self.spec = spec
        self.config = config or SNRConfig()
        self.routing = routing or RoutingConfig()

    def availability(self) -> Availability:
        return Availability(True, "")

    def estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        if self.spec.requires_reference and not item.clean_reference_path:
            raise ValueError(f"{self.spec.algorithm_id} requires clean_reference_path")
        return self._estimate_item(item, return_frames=return_frames)

    @abstractmethod
    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        raise NotImplementedError

    def _wrap_result(
        self,
        snr_db: float,
        sample_rate: int,
        duration_sec: float,
        confidence: float,
        debug: Optional[Dict[str, float]] = None,
        frame_snr_db: Optional[np.ndarray] = None,
    ) -> SNRResult:
        snr_db = clamp(snr_db, self.config.min_snr_db, self.config.max_snr_db)
        return SNRResult(
            snr_db=snr_db,
            route=route_snr(snr_db, self.routing),
            confidence=clamp(confidence, 0.0, 1.0),
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            frame_snr_db=frame_snr_db,
            debug=debug or {},
        )


class NativeAlgorithm(BaseAlgorithm):
    def _load_context(self, path: str) -> SignalContext:
        audio, sample_rate = load_audio(path, target_sample_rate=self.config.target_sample_rate, mono=True)
        duration_sec = audio.size / float(sample_rate) if sample_rate else 0.0
        audio = np.asarray(audio, dtype=np.float64)
        centered = audio - np.mean(audio) if audio.size else audio

        frame_length = max(32, int(sample_rate * self.config.frame_ms / 1000.0))
        hop_length = max(16, int(sample_rate * self.config.hop_ms / 1000.0))
        frames = frame_signal(centered, frame_length=frame_length, hop_length=hop_length)
        energy_db = power_db(frames)
        flatness = spectral_flatness(frames)
        window = np.hanning(frames.shape[1])
        spectrum = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2 + EPS
        freqs = np.fft.rfftfreq(frames.shape[1], d=1.0 / sample_rate)
        speech_band_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        speech_band_ratio = np.sum(spectrum[:, speech_band_mask], axis=1) / np.sum(spectrum, axis=1)

        return SignalContext(
            audio=centered,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            frames=frames,
            energy_db=energy_db,
            flatness=flatness,
            spectrum=spectrum,
            freqs=freqs,
            speech_band_ratio=speech_band_ratio,
        )


class WADASNRAlgorithm(BaseAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="wada_snr",
            display_name="WADA-SNR",
            implementation_mode="native",
            note="Classic no-reference WADA-SNR.",
        )
        super().__init__(spec=spec, config=config, routing=routing)
        self._estimator = HybridSNREstimator(config=self.config, routing=self.routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        audio, sample_rate = load_audio(item.path, target_sample_rate=self.config.target_sample_rate, mono=True)
        duration_sec = audio.size / float(sample_rate) if sample_rate else 0.0
        snr_db, edge = self._estimator._wada_snr(audio - np.mean(audio))
        confidence = 0.35 if edge else 0.75
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            confidence=confidence,
            debug={"wada_edge": 1.0 if edge else 0.0},
        )


class EnergyBasedSNRAlgorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="energy_based_snr",
            display_name="Energy-based SNR",
            implementation_mode="native",
            note="Simple VAD-like percentile energy ratio baseline.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        q20 = float(np.quantile(ctx.energy_db, 0.20))
        q75 = float(np.quantile(ctx.energy_db, 0.75))
        speech = ctx.energy_db >= q75
        noise = ctx.energy_db <= q20
        speech_level_db = float(np.median(ctx.energy_db[speech]))
        noise_floor_db = float(np.median(ctx.energy_db[noise]))
        snr_db = speech_level_db - noise_floor_db
        dynamic_range_db = float(np.quantile(ctx.energy_db, 0.90) - np.quantile(ctx.energy_db, 0.10))
        confidence = clamp(dynamic_range_db / 18.0, 0.15, 0.95)
        frame_snr_db = np.clip(ctx.energy_db - noise_floor_db, self.config.min_snr_db, self.config.max_snr_db) if return_frames else None
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            frame_snr_db=frame_snr_db,
            debug={
                "speech_level_db": speech_level_db,
                "noise_floor_db": noise_floor_db,
                "dynamic_range_db": dynamic_range_db,
            },
        )


class PyNoiseLevelAlgorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="py_noise_level",
            display_name="PyNoiseLevel-style",
            implementation_mode="native",
            note="Non-speech noise floor estimate from low-energy/high-flatness frames.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        flat_q70 = float(np.quantile(ctx.flatness, 0.70))
        q30 = float(np.quantile(ctx.energy_db, 0.30))
        q80 = float(np.quantile(ctx.energy_db, 0.80))
        noise = (ctx.energy_db <= q30) | ((ctx.flatness >= flat_q70) & (ctx.energy_db <= np.median(ctx.energy_db)))
        speech = (ctx.energy_db >= q80) & (ctx.flatness <= np.quantile(ctx.flatness, 0.55))
        if np.sum(noise) < 3:
            noise = ctx.energy_db <= np.quantile(ctx.energy_db, 0.20)
        if np.sum(speech) < 3:
            speech = ctx.energy_db >= q80
        noise_floor_db = float(np.median(ctx.energy_db[noise]))
        speech_level_db = float(np.median(ctx.energy_db[speech]))
        snr_db = speech_level_db - noise_floor_db
        confidence = clamp(0.4 * np.mean(noise) / 0.2 + 0.6 * np.mean(speech) / 0.2, 0.10, 0.95)
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            debug={
                "speech_level_db": speech_level_db,
                "noise_floor_db": noise_floor_db,
                "noise_ratio": float(np.mean(noise)),
                "speech_ratio": float(np.mean(speech)),
            },
        )


class AdaptiveSNREstimatorAlgorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="adaptive_snr_estimator",
            display_name="Adaptive SNR Estimator",
            implementation_mode="native",
            note="Adaptive frame-energy noise tracking without explicit VAD.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        power = np.mean(np.square(ctx.frames), axis=1) + EPS
        window = 20
        tracked_noise = np.empty_like(power)
        for index in range(power.size):
            start = max(0, index - window + 1)
            tracked_noise[index] = np.quantile(power[start : index + 1], 0.15)
        frame_snr_lin = np.maximum(power - tracked_noise, EPS) / tracked_noise
        speech = power >= np.quantile(power, 0.65)
        snr_db = float(np.median(10.0 * np.log10(frame_snr_lin[speech] + EPS)))
        confidence = clamp((np.quantile(ctx.energy_db, 0.90) - np.quantile(ctx.energy_db, 0.10)) / 16.0, 0.15, 0.98)
        frame_snr_db = np.clip(10.0 * np.log10(frame_snr_lin + EPS), self.config.min_snr_db, self.config.max_snr_db) if return_frames else None
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            frame_snr_db=frame_snr_db,
            debug={
                "tracked_noise_power": float(np.median(tracked_noise)),
                "speech_power": float(np.median(power[speech])),
            },
        )


class Noisex92Algorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="noisex92_snr",
            display_name="Noisex-92 SNR",
            implementation_mode="native",
            note="Spectral minimum statistics inspired estimator.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        spectrum = ctx.spectrum
        tracked_noise = np.empty_like(spectrum)
        tracked_noise[0] = spectrum[0]
        for index in range(1, spectrum.shape[0]):
            smoothed = 0.92 * tracked_noise[index - 1] + 0.08 * spectrum[index]
            tracked_noise[index] = np.minimum(smoothed, spectrum[index])

        speech = ctx.energy_db >= np.quantile(ctx.energy_db, 0.65)
        signal_power = np.sum(spectrum[speech], axis=1)
        noise_power = np.sum(tracked_noise[speech], axis=1)
        snr_db = float(np.median(10.0 * np.log10(np.maximum(signal_power - noise_power, EPS) / noise_power)))
        confidence = clamp((np.quantile(ctx.energy_db, 0.90) - np.quantile(ctx.energy_db, 0.10)) / 15.0, 0.10, 0.98)
        frame_snr_db = None
        if return_frames:
            total_signal = np.sum(spectrum, axis=1)
            total_noise = np.sum(tracked_noise, axis=1)
            frame_snr_db = np.clip(10.0 * np.log10(np.maximum(total_signal - total_noise, EPS) / total_noise), self.config.min_snr_db, self.config.max_snr_db)
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            frame_snr_db=frame_snr_db,
            debug={
                "tracked_noise_db": float(10.0 * np.log10(np.median(np.sum(tracked_noise, axis=1)) + EPS)),
                "speech_frames_ratio": float(np.mean(speech)),
            },
        )


class NISTSTNRProxyAlgorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="nist_stnr",
            display_name="NIST STNR",
            implementation_mode="proxy",
            note="Proxy implementation based on speech-band energy contrast, not official NIST code.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        speech_band = (ctx.freqs >= 300.0) & (ctx.freqs <= 3400.0)
        band_db = 10.0 * np.log10(np.sum(ctx.spectrum[:, speech_band], axis=1) + EPS)
        speech = (band_db >= np.quantile(band_db, 0.75)) & (ctx.speech_band_ratio >= np.quantile(ctx.speech_band_ratio, 0.55))
        noise = (band_db <= np.quantile(band_db, 0.20)) | (ctx.speech_band_ratio <= np.quantile(ctx.speech_band_ratio, 0.25))
        if np.sum(speech) < 3:
            speech = band_db >= np.quantile(band_db, 0.75)
        if np.sum(noise) < 3:
            noise = band_db <= np.quantile(band_db, 0.20)
        speech_level_db = float(np.median(band_db[speech]))
        noise_floor_db = float(np.median(band_db[noise]))
        snr_db = speech_level_db - noise_floor_db
        confidence = clamp(np.mean(speech) + np.mean(noise), 0.15, 0.90)
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            debug={
                "speech_level_db": speech_level_db,
                "noise_floor_db": noise_floor_db,
                "speech_band_ratio_median": float(np.median(ctx.speech_band_ratio)),
            },
        )


class ITUP501ProxyAlgorithm(NativeAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="itu_p501",
            display_name="ITU-T P.501",
            implementation_mode="proxy",
            note="Proxy implementation based on multiband energy + VAD logic, not official ITU code.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        ctx = self._load_context(item.path)
        bands = [(250, 500), (500, 1000), (1000, 2000), (2000, 3500)]
        band_snrs = []
        weights = []
        for low, high in bands:
            mask = (ctx.freqs >= low) & (ctx.freqs < high)
            if not np.any(mask):
                continue
            band_db = 10.0 * np.log10(np.sum(ctx.spectrum[:, mask], axis=1) + EPS)
            speech = band_db >= np.quantile(band_db, 0.80)
            noise = band_db <= np.quantile(band_db, 0.20)
            if np.sum(speech) < 2 or np.sum(noise) < 2:
                continue
            band_snr = float(np.median(band_db[speech]) - np.median(band_db[noise]))
            weight = float(np.std(band_db))
            band_snrs.append(band_snr)
            weights.append(max(weight, EPS))

        if not band_snrs:
            raise ValueError("itu_p501 proxy could not derive multiband estimate")

        snr_db = float(np.average(np.asarray(band_snrs), weights=np.asarray(weights)))
        confidence = clamp(float(np.mean(weights)) / 12.0, 0.10, 0.90)
        debug = {f"band_{index}_snr_db": value for index, value in enumerate(band_snrs)}
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=ctx.sample_rate,
            duration_sec=ctx.duration_sec,
            confidence=confidence,
            debug=debug,
        )


class SDRISRProxyAlgorithm(BaseAlgorithm):
    def __init__(self, config: SNRConfig | None = None, routing: RoutingConfig | None = None) -> None:
        spec = AlgorithmSpec(
            algorithm_id="sdr_isr_sar",
            display_name="SDR / ISR / SAR",
            implementation_mode="reference_required",
            requires_reference=True,
            note="Reference-based SDR-style estimate; requires clean_reference_path.",
        )
        super().__init__(spec=spec, config=config, routing=routing)

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        noisy, sample_rate = load_audio(item.path, target_sample_rate=self.config.target_sample_rate, mono=True)
        clean, clean_sample_rate = load_audio(
            item.clean_reference_path,
            target_sample_rate=self.config.target_sample_rate,
            mono=True,
        )
        if sample_rate != clean_sample_rate:
            raise ValueError("reference sample rate mismatch after resampling")

        length = min(noisy.shape[0], clean.shape[0])
        noisy = noisy[:length]
        clean = clean[:length]
        residual = noisy - clean
        signal_power = float(np.mean(clean**2) + EPS)
        residual_power = float(np.mean(residual**2) + EPS)
        sdr_db = 10.0 * np.log10(signal_power / residual_power)
        duration_sec = length / float(sample_rate) if sample_rate else 0.0
        confidence = 1.0
        return self._wrap_result(
            snr_db=sdr_db,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            confidence=confidence,
            debug={
                "signal_power": signal_power,
                "residual_power": residual_power,
            },
        )


class ExternalCommandAlgorithm(BaseAlgorithm):
    def __init__(
        self,
        spec: AlgorithmSpec,
        command_template: str | None,
        config: SNRConfig | None = None,
        routing: RoutingConfig | None = None,
    ) -> None:
        super().__init__(spec=spec, config=config, routing=routing)
        self.command_template = command_template

    def availability(self) -> Availability:
        if not self.command_template:
            return Availability(False, "No external command configured")
        return Availability(True, "")

    def _estimate_item(self, item: DatasetItem, return_frames: bool = False) -> SNRResult:
        if not self.command_template:
            raise ValueError(f"{self.spec.algorithm_id} has no external command configured")

        command = self.command_template.format(
            path=item.path,
            clean_reference_path=item.clean_reference_path or "",
            return_frames=str(return_frames).lower(),
        )
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - started
        payload = json.loads(completed.stdout.strip())
        snr_db = float(payload["snr_db"])
        confidence = float(payload.get("confidence", 0.7))
        sample_rate = int(payload.get("sample_rate", self.config.target_sample_rate))
        duration_sec = float(payload.get("duration_sec", 0.0))
        debug = dict(payload.get("debug", {}))
        debug["external_elapsed_ms"] = elapsed * 1000.0
        frame_snr_db = None
        if return_frames and "frame_snr_db" in payload:
            frame_snr_db = np.asarray(payload["frame_snr_db"], dtype=np.float64)
        return self._wrap_result(
            snr_db=snr_db,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            confidence=confidence,
            debug=debug,
            frame_snr_db=frame_snr_db,
        )


def _external_spec(algorithm_id: str, display_name: str, note: str) -> AlgorithmSpec:
    return AlgorithmSpec(
        algorithm_id=algorithm_id,
        display_name=display_name,
        implementation_mode="external",
        requires_external_command=True,
        note=note,
    )


def build_algorithm_registry(
    external_commands: Optional[Mapping[str, str]] = None,
    config: SNRConfig | None = None,
    routing: RoutingConfig | None = None,
) -> Dict[str, BaseAlgorithm]:
    external_commands = dict(external_commands or {})
    registry: Dict[str, BaseAlgorithm] = {
        "wada_snr": WADASNRAlgorithm(config=config, routing=routing),
        "energy_based_snr": EnergyBasedSNRAlgorithm(config=config, routing=routing),
        "nist_stnr": NISTSTNRProxyAlgorithm(config=config, routing=routing),
        "itu_p501": ITUP501ProxyAlgorithm(config=config, routing=routing),
        "noisex92_snr": Noisex92Algorithm(config=config, routing=routing),
        "py_noise_level": PyNoiseLevelAlgorithm(config=config, routing=routing),
        "adaptive_snr_estimator": AdaptiveSNREstimatorAlgorithm(config=config, routing=routing),
        "sdr_isr_sar": SDRISRProxyAlgorithm(config=config, routing=routing),
        "dnsmos_bak": ExternalCommandAlgorithm(
            spec=_external_spec("dnsmos_bak", "DNSMOS (BAK)", "Requires external DNSMOS runner."),
            command_template=external_commands.get("dnsmos_bak"),
            config=config,
            routing=routing,
        ),
        "deep_snr": ExternalCommandAlgorithm(
            spec=_external_spec("deep_snr", "DeepSNR / DNN-SNR", "Requires external DeepSNR runner."),
            command_template=external_commands.get("deep_snr"),
            config=config,
            routing=routing,
        ),
        "wav2vec_snr": ExternalCommandAlgorithm(
            spec=_external_spec("wav2vec_snr", "Wav2Vec-SNR", "Requires external wav2vec-based runner."),
            command_template=external_commands.get("wav2vec_snr"),
            config=config,
            routing=routing,
        ),
        "dnsmos_p835": ExternalCommandAlgorithm(
            spec=_external_spec("dnsmos_p835", "DNSMOS P.835", "Requires external DNSMOS P.835 runner."),
            command_template=external_commands.get("dnsmos_p835"),
            config=config,
            routing=routing,
        ),
    }
    return registry


def list_candidate_algorithms(external_commands: Optional[Mapping[str, str]] = None) -> list[AlgorithmSpec]:
    return [algorithm.spec for algorithm in build_algorithm_registry(external_commands=external_commands).values()]
