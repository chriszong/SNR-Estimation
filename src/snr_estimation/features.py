from __future__ import annotations

import numpy as np


EPS = 1e-10


def frame_signal(signal: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("frame_signal expects a 1-D signal")
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive")

    if signal.size < frame_length:
        signal = np.pad(signal, (0, frame_length - signal.size))

    total = signal.size
    frame_count = 1 + int(np.ceil(max(0, total - frame_length) / float(hop_length)))
    padded = (frame_count - 1) * hop_length + frame_length

    if padded > total:
        signal = np.pad(signal, (0, padded - total))

    strides = (signal.strides[0] * hop_length, signal.strides[0])
    shape = (frame_count, frame_length)
    return np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides).copy()


def rms_energy(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float64)
    return np.sqrt(np.mean(np.square(frames), axis=1) + EPS)


def power_db(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float64)
    power = np.mean(np.square(frames), axis=1) + EPS
    return 10.0 * np.log10(power)


def spectral_flatness(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 2:
        raise ValueError("spectral_flatness expects 2-D frames")

    window = np.hanning(frames.shape[1])
    spectrum = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2 + EPS
    geometric_mean = np.exp(np.mean(np.log(spectrum), axis=1))
    arithmetic_mean = np.mean(spectrum, axis=1)
    return geometric_mean / arithmetic_mean


def clamp(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))
