from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np


def _rankdata(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)

    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    return ranks


def spearman_rho(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size != y_pred.size or y_true.size < 2:
        raise ValueError("spearman_rho expects arrays with the same length >= 2")

    true_ranks = _rankdata(y_true)
    pred_ranks = _rankdata(y_pred)
    true_centered = true_ranks - np.mean(true_ranks)
    pred_centered = pred_ranks - np.mean(pred_ranks)
    denom = np.sqrt(np.sum(true_centered ** 2) * np.sum(pred_centered ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(true_centered * pred_centered) / denom)


def bin_edges_to_index(values: Sequence[float], bins: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.digitize(values, bins, right=False)


def bin_accuracy(y_true: Sequence[float], y_pred: Sequence[float], bins: Sequence[float]) -> float:
    true_idx = bin_edges_to_index(y_true, bins)
    pred_idx = bin_edges_to_index(y_pred, bins)
    return float(np.mean(true_idx == pred_idx))


def threshold_f1(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    threshold: float,
    positive_when_below: bool = True,
) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if positive_when_below:
        true_pos = y_true < threshold
        pred_pos = y_pred < threshold
    else:
        true_pos = y_true >= threshold
        pred_pos = y_pred >= threshold

    tp = float(np.sum(true_pos & pred_pos))
    fp = float(np.sum(~true_pos & pred_pos))
    fn = float(np.sum(true_pos & ~pred_pos))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def recall_clean_detection(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    clean_threshold: float = 20.0,
) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    positives = y_true >= clean_threshold
    predicted = y_pred >= clean_threshold
    tp = float(np.sum(positives & predicted))
    fn = float(np.sum(positives & ~predicted))
    return tp / (tp + fn) if tp + fn else 0.0


def far_noise_misjudge(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    noisy_threshold: float = 5.0,
    predicted_clean_threshold: float = 20.0,
) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    negatives = y_true < noisy_threshold
    false_accept = negatives & (y_pred >= predicted_clean_threshold)
    true_reject = negatives & (y_pred < predicted_clean_threshold)

    fp = float(np.sum(false_accept))
    tn = float(np.sum(true_reject))
    return fp / (fp + tn) if fp + tn else 0.0


def snr_distribution(values: Sequence[float], bins: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    counts, edges = np.histogram(values, bins=[-np.inf, *bins, np.inf])
    total = max(1, int(np.sum(counts)))
    labels = []
    for idx in range(len(counts)):
        left = edges[idx]
        right = edges[idx + 1]
        if idx == 0:
            labels.append(f"<{bins[0]}")
        elif idx == len(counts) - 1:
            labels.append(f">={bins[-1]}")
        else:
            labels.append(f"{bins[idx-1]}-{bins[idx]}")
    return {label: float(count / total) for label, count in zip(labels, counts)}


@dataclass(frozen=True)
class EvaluationSummary:
    spearman_rho: float
    bin_accuracy: float
    threshold_f1: float
    clean_recall: float
    noise_far: float
    snr_distribution: Dict[str, float]


def evaluate_predictions(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    bins: Sequence[float] = (0.0, 5.0, 20.0),
    threshold: float = 5.0,
) -> EvaluationSummary:
    return EvaluationSummary(
        spearman_rho=spearman_rho(y_true, y_pred),
        bin_accuracy=bin_accuracy(y_true, y_pred, bins=bins),
        threshold_f1=threshold_f1(y_true, y_pred, threshold=threshold, positive_when_below=True),
        clean_recall=recall_clean_detection(y_true, y_pred, clean_threshold=bins[-1]),
        noise_far=far_noise_misjudge(
            y_true,
            y_pred,
            noisy_threshold=threshold,
            predicted_clean_threshold=bins[-1],
        ),
        snr_distribution=snr_distribution(y_pred, bins=bins),
    )
