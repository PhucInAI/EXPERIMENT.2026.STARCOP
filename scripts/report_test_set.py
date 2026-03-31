import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_test_set import evaluate_run

DEFAULT_EXPERIMENTS_ROOT = REPO_ROOT / "experiments"
PERCENT_METRIC_KEYS = {
    "precision",
    "recall",
    "f1score",
    "auprc",
    "iou",
    "accuracy",
    "classification_f1score",
    "classification_accuracy",
    "FPR_no_plume",
    "paper_f1_strong",
    "paper_f1_weak",
    "paper_FPR_by_tile",
    "paper_AUPRC",
    "paper_FPR_no_plume_tiles",
}
PRINT_METRIC_KEYS = [
    "paper_f1_strong",
    "paper_f1_weak",
    "paper_FPR_by_tile",
    "paper_AUPRC",
    "f1score",
    "precision",
    "recall",
    "classification_f1score",
    "classification_accuracy",
    "FPR_no_plume",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the latest N runs of an experiment on the test set and report mean +- std."
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        required=True,
        help='Experiment folder name under experiments/, e.g. "HyperSTARCOP_magic_rgb"',
    )
    parser.add_argument(
        "--experiments-root",
        type=str,
        default=str(DEFAULT_EXPERIMENTS_ROOT),
        help="Root folder that contains experiment subfolders",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="How many latest runs to evaluate (default: 5)",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Optional override for cfg.dataset.root_folder",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional override for dataloader.num_workers during evaluation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Device to run on: "auto", "cpu", "cuda", or "cuda:0"',
    )
    parser.add_argument(
        "--save-plots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-sample PNG plots for each run (default: disabled for faster reporting)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-sample metrics while validating",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Use PyTorch weights-only checkpoint loading. Leave this off for STARCOP training checkpoints.",
    )
    parser.add_argument(
        "--paper-qplume-threshold",
        type=float,
        default=1000.0,
        help="qplume threshold in kg/h for paper-style strong/weak split.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Path to save the aggregated JSON report. Defaults to experiments/<name>/test_report_latest_<N>.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the selected latest runs without evaluating them",
    )
    return parser.parse_args()


def _parse_run_timestamp(run_dir: Path):
    try:
        return datetime.strptime(run_dir.name, "%Y-%m-%d_%H-%M")
    except ValueError:
        return None


def _find_latest_run_dirs(experiment_dir: Path, num_runs: int):
    valid_runs = []
    for child in experiment_dir.iterdir():
        if not child.is_dir():
            continue

        timestamp = _parse_run_timestamp(child)
        if timestamp is None:
            continue

        if not (child / ".hydra" / "config.yaml").exists():
            continue
        if not (child / "final_checkpoint_model.ckpt").exists():
            continue

        valid_runs.append((timestamp, child))

    valid_runs.sort(key=lambda item: item[0])
    if len(valid_runs) < num_runs:
        raise ValueError(
            f"Requested {num_runs} runs for {experiment_dir.name}, but found only {len(valid_runs)} valid runs. "
            f"Use --num-runs to lower the requirement or add more completed runs."
        )

    return [path for _, path in valid_runs[-num_runs:]]


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _float_or_nan(value):
    if value is None:
        return float("nan")
    value = float(value)
    if math.isnan(value):
        return float("nan")
    return value


def _compute_stats(values, scale: float = 1.0):
    series = pd.Series([_float_or_nan(value) for value in values], dtype="float64")
    valid = series.dropna()
    if valid.empty:
        return {
            "values": [None if pd.isna(v) else float(v) for v in series.tolist()],
            "mean": float("nan"),
            "std": float("nan"),
            "formatted": "nan +- nan",
        }

    mean = float(valid.mean())
    std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    return {
        "values": [None if pd.isna(v) else float(v) for v in series.tolist()],
        "mean": mean,
        "std": std,
        "formatted": f"{mean * scale:.4f} +- {std * scale:.4f}",
    }


def _aggregate_numeric_summaries(per_run_summaries):
    numeric_key_sets = []
    for summary in per_run_summaries:
        numeric_key_sets.append({key for key, value in summary.items() if _is_number(value)})

    numeric_keys = sorted(set.intersection(*numeric_key_sets)) if numeric_key_sets else []
    aggregated = {}
    for key in numeric_keys:
        stats = _compute_stats([summary[key] for summary in per_run_summaries])
        if key in PERCENT_METRIC_KEYS:
            percent_stats = _compute_stats([summary[key] for summary in per_run_summaries], scale=100.0)
            stats["mean_percent"] = percent_stats["mean"] * 100.0
            stats["std_percent"] = percent_stats["std"] * 100.0
            stats["formatted_percent"] = f"{stats['mean_percent']:.2f} +- {stats['std_percent']:.2f}"
        aggregated[key] = stats

    return aggregated


def _aggregate_event_bins(per_run_results):
    if not per_run_results:
        return []

    first_bins = per_run_results[0]["paper_metrics"]["figure7_single_run"]["plumes_captured_by_event_size"]
    aggregated_bins = []
    for idx, first_bin in enumerate(first_bins):
        label = first_bin["label"]
        capture_values = []
        positive_values = []
        num_tiles_values = []
        for result in per_run_results:
            current_bin = result["paper_metrics"]["figure7_single_run"]["plumes_captured_by_event_size"][idx]
            if current_bin["label"] != label:
                raise ValueError("Event-size bins are inconsistent across runs.")
            capture_values.append(current_bin["plumes_captured_fraction"])
            positive_values.append(current_bin["predicted_positive_fraction"])
            num_tiles_values.append(current_bin["num_tiles"])

        aggregated_bins.append(
            {
                "label": label,
                "qplume_min_kgph": first_bin["qplume_min_kgph"],
                "qplume_max_kgph": first_bin["qplume_max_kgph"],
                "num_tiles": int(num_tiles_values[0]),
                "plumes_captured_fraction": _compute_stats(capture_values),
                "plumes_captured_percent": {
                    "mean": _compute_stats(capture_values, scale=100.0)["mean"] * 100.0,
                    "std": _compute_stats(capture_values, scale=100.0)["std"] * 100.0,
                    "formatted": f"{_compute_stats(capture_values)['mean'] * 100.0:.2f} +- {_compute_stats(capture_values)['std'] * 100.0:.2f}",
                },
                "predicted_positive_fraction": _compute_stats(positive_values),
                "predicted_positive_percent": {
                    "mean": _compute_stats(positive_values, scale=100.0)["mean"] * 100.0,
                    "std": _compute_stats(positive_values, scale=100.0)["std"] * 100.0,
                    "formatted": f"{_compute_stats(positive_values)['mean'] * 100.0:.2f} +- {_compute_stats(positive_values)['std'] * 100.0:.2f}",
                },
            }
        )

    return aggregated_bins


def _build_text_report(report_data):
    lines = [
        f"Experiment: {report_data['experiment_name']}",
        f"Runs evaluated: {report_data['num_runs_evaluated']}",
        "Selection rule: latest timestamped run directories by name (YYYY-MM-DD_HH-MM)",
        "",
        "Selected runs:",
    ]
    for run_dir in report_data["selected_runs"]:
        lines.append(f"- {run_dir}")

    lines.extend(["", "Aggregate mean +- std across runs:"])
    for key in PRINT_METRIC_KEYS:
        metric = report_data["aggregate_metrics"].get(key)
        if metric is None:
            continue
        if "formatted_percent" in metric:
            lines.append(f"- {key}: {metric['formatted_percent']} %")
        else:
            lines.append(f"- {key}: {metric['formatted']}")

    lines.extend(["", "Per-run summaries:"])
    for item in report_data["per_run"]:
        lines.append(f"- {Path(item['run_dir']).name}: paper_f1_strong={item['summary']['paper_f1_strong']:.4f}, "
                     f"paper_f1_weak={item['summary']['paper_f1_weak']:.4f}, "
                     f"paper_FPR_by_tile={item['summary']['paper_FPR_by_tile']:.4f}, "
                     f"paper_AUPRC={item['summary']['paper_AUPRC']:.4f}")

    return "\n".join(lines) + "\n"


def main():
    args = parse_args()

    experiment_dir = Path(args.experiments_root).resolve() / args.experiment_name
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

    selected_runs = _find_latest_run_dirs(experiment_dir=experiment_dir, num_runs=args.num_runs)

    print(f"Selected latest {len(selected_runs)} runs for {args.experiment_name}:")
    for run_dir in selected_runs:
        print(f"- {run_dir}")

    if args.dry_run:
        return

    per_run_results = []
    for idx, run_dir in enumerate(selected_runs, start=1):
        print(f"[{idx}/{len(selected_runs)}] Evaluating {run_dir.name}")
        result = evaluate_run(
            run_dir=run_dir,
            dataset_root=args.dataset_root,
            num_workers=args.num_workers,
            device=args.device,
            save_plots=args.save_plots,
            verbose=args.verbose,
            weights_only=args.weights_only,
            paper_qplume_threshold=args.paper_qplume_threshold,
        )
        per_run_results.append(
            {
                "run_dir": str(run_dir),
                "summary": result["summary"],
                "paper_metrics": result["paper_metrics"],
                "results_agg_path": result["results_agg_path"],
                "paper_results_path": result["paper_results_path"],
            }
        )

    aggregate_metrics = _aggregate_numeric_summaries([item["summary"] for item in per_run_results])
    aggregate_event_bins = _aggregate_event_bins(per_run_results)

    output_path = (
        Path(args.output_path).resolve()
        if args.output_path
        else experiment_dir / f"test_report_latest_{len(selected_runs)}.json"
    )
    text_output_path = output_path.with_suffix(".txt")

    report_data = {
        "experiment_name": args.experiment_name,
        "experiment_dir": str(experiment_dir),
        "experiments_root": str(Path(args.experiments_root).resolve()),
        "num_runs_requested": int(args.num_runs),
        "num_runs_evaluated": int(len(selected_runs)),
        "selected_runs": [str(run_dir) for run_dir in selected_runs],
        "dataset_root_override": args.dataset_root,
        "device": args.device,
        "save_plots": bool(args.save_plots),
        "paper_qplume_threshold_kgph": float(args.paper_qplume_threshold),
        "note": "Aggregate values are mean +- sample std across independently evaluated runs.",
        "per_run": per_run_results,
        "aggregate_metrics": aggregate_metrics,
        "aggregate_figure7_event_bins": aggregate_event_bins,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report_data, indent=2))
    text_output_path.write_text(_build_text_report(report_data))

    print(f"Saved JSON report to: {output_path}")
    print(f"Saved text report to: {text_output_path}")
    print("Aggregate mean +- std:")
    for key in PRINT_METRIC_KEYS:
        metric = aggregate_metrics.get(key)
        if metric is None:
            continue
        if "formatted_percent" in metric:
            print(f"- {key}: {metric['formatted_percent']} %")
        else:
            print(f"- {key}: {metric['formatted']}")


if __name__ == "__main__":
    main()
