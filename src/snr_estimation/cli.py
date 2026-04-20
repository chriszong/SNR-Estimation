from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, List, Sequence

from snr_estimation.algorithms import list_candidate_algorithms
from snr_estimation.benchmark import run_benchmark
from snr_estimation.estimators import HybridSNREstimator
from snr_estimation.metrics import evaluate_predictions


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _estimate_path(path: str, return_frames: bool = False) -> dict:
    estimator = HybridSNREstimator()
    started = time.perf_counter()
    result = estimator.estimate_file(path, return_frames=return_frames)
    elapsed = time.perf_counter() - started
    payload = result.to_dict(include_frames=return_frames)
    payload["path"] = path
    payload["processing_ms"] = round(elapsed * 1000.0, 6)
    payload["rtf"] = round(elapsed / max(result.duration_sec, 1e-6), 6)
    return payload


def _read_manifest(path: Path, path_column: str) -> List[str]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".lst"}:
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if suffix == ".csv":
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or path_column not in reader.fieldnames:
                raise ValueError(f"CSV manifest must contain column '{path_column}'")
            return [row[path_column] for row in reader if row.get(path_column)]
    if suffix in AUDIO_EXTENSIONS:
        return [str(path)]
    raise ValueError(f"Unsupported manifest or audio file type: {path}")


def _collect_paths(input_path: str, recursive: bool, glob_pattern: str, path_column: str) -> List[str]:
    path = Path(input_path)
    if path.is_dir():
        iterator = path.rglob(glob_pattern) if recursive else path.glob(glob_pattern)
        return sorted(str(candidate) for candidate in iterator if candidate.suffix.lower() in AUDIO_EXTENSIONS)
    return _read_manifest(path, path_column=path_column)


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    flattened_rows = []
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
        flattened_rows.append(flat)

    fieldnames = sorted({key for row in flattened_rows for key in row.keys()})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flattened_rows)


def _cmd_estimate(args: argparse.Namespace) -> int:
    payload = _estimate_path(args.input, return_frames=args.frames)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"path={payload['path']}")
        print(f"snr_db={payload['snr_db']:.3f}")
        print(f"route={payload['route']}")
        print(f"confidence={payload['confidence']:.3f}")
        print(f"processing_ms={payload['processing_ms']:.3f}")
        print(f"rtf={payload['rtf']:.4f}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    paths = _collect_paths(args.input, recursive=args.recursive, glob_pattern=args.glob, path_column=args.path_column)
    if not paths:
        raise ValueError("No audio files found")

    if args.workers == 1:
        rows = [_estimate_path(path, return_frames=args.frames) for path in paths]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(_estimate_path, paths, [args.frames] * len(paths)))

    if args.output:
        _write_csv(Path(args.output), rows)
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    rows = []
    with Path(args.input).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    y_true = [float(row[args.true_column]) for row in rows]
    y_pred = [float(row[args.pred_column]) for row in rows]
    bins = tuple(float(item) for item in args.bins)
    summary = evaluate_predictions(y_true, y_pred, bins=bins, threshold=args.threshold)
    print(json.dumps(summary.__dict__, ensure_ascii=False, indent=2))
    return 0


def _load_external_commands(path: str | None) -> dict:
    if not path:
        return {}
    with Path(path).open() as handle:
        return json.load(handle)


def _cmd_list_algorithms(args: argparse.Namespace) -> int:
    external_commands = _load_external_commands(args.external_config)
    rows = []
    for spec in list_candidate_algorithms(external_commands=external_commands):
        rows.append(
            {
                "algorithm_id": spec.algorithm_id,
                "display_name": spec.display_name,
                "implementation_mode": spec.implementation_mode,
                "requires_reference": spec.requires_reference,
                "requires_external_command": spec.requires_external_command,
                "note": spec.note,
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    external_commands = _load_external_commands(args.external_config)
    algorithm_ids = None
    if args.algorithms and args.algorithms.lower() != "all":
        algorithm_ids = [part.strip() for part in args.algorithms.split(",") if part.strip()]

    payload = run_benchmark(
        manifest_path=args.input,
        output_dir=args.output_dir,
        algorithm_ids=algorithm_ids,
        path_column=args.path_column,
        true_column=args.true_column,
        clean_reference_column=args.clean_reference_column,
        external_commands=external_commands,
        return_frames=args.frames,
        workers=args.workers,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast no-reference speech SNR estimation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    estimate_parser = subparsers.add_parser("estimate", help="Estimate SNR for a single audio file")
    estimate_parser.add_argument("input", help="Audio file path")
    estimate_parser.add_argument("--frames", action="store_true", help="Include frame-level SNR sequence")
    estimate_parser.add_argument("--json", action="store_true", help="Print JSON output")
    estimate_parser.set_defaults(func=_cmd_estimate)

    batch_parser = subparsers.add_parser("batch", help="Batch estimate audio files")
    batch_parser.add_argument("input", help="Input directory, audio file, txt manifest, or csv manifest")
    batch_parser.add_argument("--output", help="Output CSV path")
    batch_parser.add_argument("--recursive", action="store_true", help="Recursively scan directories")
    batch_parser.add_argument("--glob", default="*.*", help="Glob pattern for directory scanning")
    batch_parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    batch_parser.add_argument("--path-column", default="path", help="CSV manifest path column")
    batch_parser.add_argument("--frames", action="store_true", help="Include frame-level SNR sequence")
    batch_parser.set_defaults(func=_cmd_batch)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate prediction CSV")
    evaluate_parser.add_argument("input", help="CSV containing labels and predictions")
    evaluate_parser.add_argument("--true-column", default="true_snr", help="Ground-truth SNR column")
    evaluate_parser.add_argument("--pred-column", default="pred_snr", help="Predicted SNR column")
    evaluate_parser.add_argument("--bins", nargs="+", default=[0, 5, 20], help="Bin thresholds")
    evaluate_parser.add_argument("--threshold", type=float, default=5.0, help="Threshold used by threshold_f1")
    evaluate_parser.set_defaults(func=_cmd_evaluate)

    list_parser = subparsers.add_parser("list-algorithms", help="List candidate algorithms and implementation status")
    list_parser.add_argument("--external-config", help="JSON mapping algorithm_id to external command template")
    list_parser.set_defaults(func=_cmd_list_algorithms)

    benchmark_parser = subparsers.add_parser("benchmark", help="Run each algorithm independently on a dataset manifest")
    benchmark_parser.add_argument("input", help="CSV manifest path")
    benchmark_parser.add_argument("--output-dir", required=True, help="Output directory for predictions and summary")
    benchmark_parser.add_argument("--algorithms", default="all", help="Comma-separated algorithm ids or 'all'")
    benchmark_parser.add_argument("--path-column", default="path", help="Manifest path column")
    benchmark_parser.add_argument("--true-column", default="true_snr", help="Manifest ground-truth SNR column")
    benchmark_parser.add_argument(
        "--clean-reference-column",
        default="clean_reference_path",
        help="Manifest clean reference path column for reference-based algorithms",
    )
    benchmark_parser.add_argument("--external-config", help="JSON mapping algorithm_id to external command template")
    benchmark_parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    benchmark_parser.add_argument("--frames", action="store_true", help="Include frame-level SNR sequence in predictions")
    benchmark_parser.set_defaults(func=_cmd_benchmark)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
