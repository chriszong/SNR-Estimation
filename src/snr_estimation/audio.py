from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path,
    target_sample_rate: int | None = 16000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path), always_2d=False)
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim == 2 and mono:
        audio = np.mean(audio, axis=1)

    if target_sample_rate and sample_rate != target_sample_rate:
        audio = resample_linear(audio, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate

    if audio.ndim != 1:
        raise ValueError(f"Expected 1-D mono audio after loading, got shape {audio.shape}")

    return audio, sample_rate


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return np.asarray(audio, dtype=np.float64)

    audio = np.asarray(audio, dtype=np.float64)
    if audio.size < 2:
        return audio.copy()

    duration = audio.shape[0] / float(src_sr)
    new_length = max(1, int(round(duration * dst_sr)))

    src_times = np.arange(audio.shape[0], dtype=np.float64) / float(src_sr)
    dst_times = np.arange(new_length, dtype=np.float64) / float(dst_sr)
    return np.interp(dst_times, src_times, audio).astype(np.float64)
