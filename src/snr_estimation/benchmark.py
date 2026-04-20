from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from snr_estimation.algorithms import DatasetItem, build_algorithm_registry
from snr_estimation.metrics import evaluate_predictions, snr_distribution


def load_manifest(
    manifest_path: str | Path,
    path_column: str = "path",
    true_column: str = "true_snr",
    clean_reference_column: str = "clean_reference_path",
) -> List[DatasetItem]:
    manifest_path = Path(manifest_path)
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or path_column not in reader.fieldnames:
            raise ValueError(f"Manifest must contain '{path_column}' column")

        items = []
        for row in reader:
            if not row.get(path_column):
                continue
            metadata = {key: value for key, value in row.items() if key not in {path_column, true_column, clean_reference_column}}
            true_snr = None
            if true_column in row and row[true_column] not in ("", None):
                true_snr = float(row[true_column])
            clean_reference_path = row.get(clean_reference_column) or None
            items.append(
                DatasetItem(
                    path=row[path_column],
                    true_snr=true_snr,
                    clean_reference_path=clean_reference_path,
                    metadata=metadata,
                )
            )
    return items


def _item_to_dict(item: DatasetItem) -> dict:
    return {
        "path": item.path,
        "true_snr": item.true_snr,
        "clean_reference_path": item.clean_reference_path,
        "metadata": item.metadata,
    }


def _dict_to_item(payload: Mapping[str, object]) -> DatasetItem:
    return DatasetItem(
        path=str(payload["path"]),
        true_snr=None if payload.get("true_snr") in (None, "") else float(payload["true_snr"]),
        clean_reference_path=str(payload["clean_reference_path"]) if payload.get("clean_reference_path") else None,
        metadata=dict(payload.get("metadata", {})),
    )


def _estimate_row(
    algorithm_id: str,
    item_payload: Mapping[str, object],
    external_commands: Optional[Mapping[str, str]] = None,
    return_frames: bool = False,
) -> dict:
    registry = build_algorithm_registry(external_commands=external_commands)
    algorithm = registry[algorithm_id]
    item = _dict_to_item(item_payload)
    started = time.perf_counter()
    try:
        result = algorithm.estimate_item(item, return_frames=return_frames)
    except Exception as exc:
        elapsed = time.perf_counter() - started
        row = {
            "algorithm_id": algorithm_id,
            "path": item.path,
            "status": "failed",
            "error": str(exc),
            "processing_ms": round(elapsed * 1000.0, 6),
        }
        if item.true_snr is not None:
            row["true_snr"] = item.true_snr
        if item.clean_reference_path:
            row["clean_reference_path"] = item.clean_reference_path
        row.update(item.metadata)
        return row

    elapsed = time.perf_counter() - started
    payload = result.to_dict(include_frames=return_frames)
    row = {
        "algorithm_id": algorithm_id,
        "path": item.path,
        "status": "ok",
        "processing_ms": round(elapsed * 1000.0, 6),
        "rtf": round(elapsed / max(result.duration_sec, 1e-6), 6),
        **payload,
    }
    if item.true_snr is not None:
        row["true_snr"] = item.true_snr
    if item.clean_reference_path:
        row["clean_reference_path"] = item.clean_reference_path
    row.update(item.metadata)
    return row


def _flatten_rows(rows: Sequence[dict]) -> List[dict]:
    flattened = []
    for row in rows:
        flat = {}
        for key, value in row.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    flat[f"debug_{subkey}"] = subvalue
            elif isinstance(value, list):
                flat[key] = json.dumps(value, ensure_ascii=False)
            else:
                flat[key] = value
        flattened.append(flat)
    return flattened


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    flattened = _flatten_rows(rows)
    fieldnames = sorted({key for row in flattened for key in row.keys()})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flattened)


def _route_distribution(routes: Sequence[str]) -> Dict[str, float]:
    if not routes:
        return {}
    total = float(len(routes))
    distribution: Dict[str, float] = {}
    for route in routes:
        distribution[route] = distribution.get(route, 0.0) + 1.0
    return {key: value / total for key, value in sorted(distribution.items())}


def _duplicate_path_stability(rows: Sequence[dict]) -> Optional[float]:
    grouped: Dict[str, list[float]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped.setdefault(str(row["path"]), []).append(float(row["snr_db"]))
    variances = [float(np.std(values)) for values in grouped.values() if len(values) > 1]
    if not variances:
        return None
    return float(np.mean(variances))


def summarize_algorithm_rows(rows: Sequence[dict]) -> dict:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    failed_rows = [row for row in rows if row.get("status") != "ok"]

    summary = {
        "num_items": len(rows),
        "num_success": len(ok_rows),
        "num_failed": len(failed_rows),
    }

    if ok_rows:
        predictions = [float(row["snr_db"]) for row in ok_rows]
        processing_ms = [float(row["processing_ms"]) for row in ok_rows]
        rtfs = [float(row.get("rtf", 0.0)) for row in ok_rows]
        routes = [str(row["route"]) for row in ok_rows]
        confidences = [float(row["confidence"]) for row in ok_rows]
        summary.update(
            {
                "mean_pred_snr_db": float(np.mean(predictions)),
                "snr_distribution": snr_distribution(predictions, bins=(0.0, 5.0, 20.0)),
                "route_distribution": _route_distribution(routes),
                "low_snr_ratio": float(np.mean(np.asarray(predictions) < 5.0)),
                "high_snr_ratio": float(np.mean(np.asarray(predictions) >= 20.0)),
                "throughput_items_per_sec": float(len(ok_rows) / max(np.sum(processing_ms) / 1000.0, 1e-6)),
                "latency_p95_ms": float(np.quantile(processing_ms, 0.95)),
                "latency_p99_ms": float(np.quantile(processing_ms, 0.99)),
                "mean_rtf": float(np.mean(rtfs)),
                "mean_confidence": float(np.mean(confidences)),
            }
        )
        stability = _duplicate_path_stability(ok_rows)
        if stability is not None:
            summary["stability_sigma"] = stability

        if all(row.get("true_snr") is not None for row in ok_rows):
            y_true = [float(row["true_snr"]) for row in ok_rows]
            metrics = evaluate_predictions(y_true, predictions, bins=(0.0, 5.0, 20.0), threshold=5.0)
            summary.update(asdict(metrics))
    return summary


def run_benchmark(
    manifest_path: str | Path,
    output_dir: str | Path,
    algorithm_ids: Optional[Sequence[str]] = None,
    path_column: str = "path",
    true_column: str = "true_snr",
    clean_reference_column: str = "clean_reference_path",
    external_commands: Optional[Mapping[str, str]] = None,
    return_frames: bool = False,
    workers: int = 1,
) -> dict:
    items = load_manifest(
        manifest_path,
        path_column=path_column,
        true_column=true_column,
        clean_reference_column=clean_reference_column,
    )
    if not items:
        raise ValueError("Manifest is empty")

    registry = build_algorithm_registry(external_commands=external_commands)
    selected_ids = list(algorithm_ids) if algorithm_ids else list(registry.keys())
    unknown = [algorithm_id for algorithm_id in selected_ids if algorithm_id not in registry]
    if unknown:
        raise ValueError(f"Unknown algorithms: {unknown}")

    output_dir = Path(output_dir)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    manifest_payload = [_item_to_dict(item) for item in items]
    combined_rows = []
    summaries = []

    for algorithm_id in selected_ids:
        algorithm = registry[algorithm_id]
        availability = algorithm.availability()

        if not availability.available:
            summaries.append(
                {
                    "algorithm_id": algorithm_id,
                    "display_name": algorithm.spec.display_name,
                    "implementation_mode": algorithm.spec.implementation_mode,
                    "available": False,
                    "skip_reason": availability.reason,
                    "note": algorithm.spec.note,
                }
            )
            continue

        if workers == 1:
            rows = [
                _estimate_row(
                    algorithm_id=algorithm_id,
                    item_payload=item_payload,
                    external_commands=external_commands,
                    return_frames=return_frames,
                )
                for item_payload in manifest_payload
            ]
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                rows = list(
                    executor.map(
                        _estimate_row,
                        [algorithm_id] * len(manifest_payload),
                        manifest_payload,
                        [external_commands] * len(manifest_payload),
                        [return_frames] * len(manifest_payload),
                    )
                )

        _write_csv(predictions_dir / f"{algorithm_id}.csv", rows)
        combined_rows.extend(rows)

        summary = summarize_algorithm_rows(rows)
        summary.update(
            {
                "algorithm_id": algorithm_id,
                "display_name": algorithm.spec.display_name,
                "implementation_mode": algorithm.spec.implementation_mode,
                "available": True,
                "note": algorithm.spec.note,
            }
        )
        summaries.append(summary)

    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "all_predictions.csv", combined_rows)
    with (output_dir / "summary.json").open("w") as handle:
        json.dump({"summaries": summaries}, handle, ensure_ascii=False, indent=2)

    return {
        "manifest_path": str(manifest_path),
        "output_dir": str(output_dir),
        "num_items": len(items),
        "algorithm_ids": selected_ids,
        "summaries": summaries,
    }
