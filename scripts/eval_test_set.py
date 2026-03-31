import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starcop.data.datamodule import Permian2019DataModule
from starcop.models.model_module import ModelModule
from starcop.validation import run_validation

PAPER_EVENT_SIZE_BINS = [
    (10.0, 500.0, "10-500"),
    (500.0, 1000.0, "500-1000"),
    (1000.0, 2000.0, "1000-2000"),
    (2000.0, None, "2000+"),
]
PAPER_TILE_ACTIVE_PIXEL_THRESHOLD = 10


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator) / float(denominator)


def _f1_from_counts(tp: float, fp: float, fn: float) -> float:
    return _safe_div(2.0 * tp, 2.0 * tp + fp + fn)


def _percent(value: float) -> float:
    if pd.isna(value):
        return float("nan")
    return float(value) * 100.0


def _load_test_metadata(dataset_root: Path) -> pd.DataFrame:
    test_meta = pd.read_csv(dataset_root / "test.csv")[["id", "qplume", "has_plume"]].rename(
        columns={"has_plume": "has_plume_meta"}
    )

    return test_meta


def _merge_results_with_test_metadata(metrics_per_id: pd.DataFrame, dataset_root: Path) -> pd.DataFrame:
    test_meta = _load_test_metadata(dataset_root)
    results_df = metrics_per_id.reset_index()
    merged = results_df.merge(test_meta, on="id", how="left", validate="one_to_one")
    if merged["qplume"].isna().any():
        missing_ids = merged.loc[merged["qplume"].isna(), "id"].tolist()[:5]
        raise ValueError(f"Missing qplume metadata for some test ids, e.g. {missing_ids}")

    merged["has_plume_meta"] = merged["has_plume_meta"].astype(bool)
    merged["pred_classification"] = merged["pred_classification"].astype(bool)
    merged["paper_pred_classification"] = merged["pred_pixels_plume"] > PAPER_TILE_ACTIVE_PIXEL_THRESHOLD
    merged["paper_captured_plume"] = merged["paper_pred_classification"] & (merged["TP"] > 0)

    return merged


def _compute_capture_rate_by_event_size(plume_tiles: pd.DataFrame):
    bins_out = []

    for lower, upper, label in PAPER_EVENT_SIZE_BINS:
        if upper is None:
            subset = plume_tiles[plume_tiles["qplume"] >= lower]
        else:
            subset = plume_tiles[(plume_tiles["qplume"] >= lower) & (plume_tiles["qplume"] < upper)]

        capture_rate = _safe_div(subset["paper_captured_plume"].sum(), len(subset))
        predicted_positive_rate = _safe_div(subset["paper_pred_classification"].sum(), len(subset))
        bins_out.append(
            {
                "label": label,
                "qplume_min_kgph": float(lower),
                "qplume_max_kgph": None if upper is None else float(upper),
                "num_tiles": int(len(subset)),
                "plumes_captured_fraction": capture_rate,
                "plumes_captured_percent": _percent(capture_rate),
                "predicted_positive_fraction": predicted_positive_rate,
                "predicted_positive_percent": _percent(predicted_positive_rate),
            }
        )

    return bins_out


def _compute_paper_metrics(
    metrics_per_id: pd.DataFrame,
    dataset_root: Path,
    qplume_threshold: float = 1000.0,
    auprc: float | None = None,
):
    merged = _merge_results_with_test_metadata(metrics_per_id=metrics_per_id, dataset_root=dataset_root)
    plume_tiles = merged[merged["has_plume_meta"]].copy()
    strong_tiles = plume_tiles[plume_tiles["qplume"] > qplume_threshold]
    weak_tiles = plume_tiles[plume_tiles["qplume"] <= qplume_threshold]

    def aggregate_f1(df: pd.DataFrame) -> float:
        return _f1_from_counts(df["TP"].sum(), df["FP"].sum(), df["FN"].sum())

    negatives = merged[~merged["has_plume_meta"]]
    false_positives = (negatives["paper_pred_classification"]).sum()
    true_negatives = (~negatives["paper_pred_classification"]).sum()

    f1_strong = aggregate_f1(strong_tiles)
    f1_weak = aggregate_f1(weak_tiles)
    fpr_by_tile = _safe_div(false_positives, false_positives + true_negatives)
    crosstab = pd.crosstab(plume_tiles["difficulty"], plume_tiles["qplume"] > qplume_threshold)

    return {
        "paper_note": "Paper tables report averages of 5 runs; this file contains single-run metrics for the evaluated checkpoint.",
        "table2_or_table1_single_run": {
            "split_definition": f"strong=qplume>{qplume_threshold} kg/h, weak=qplume<={qplume_threshold} kg/h",
            "qplume_threshold_kgph": float(qplume_threshold),
            "tile_classification_rule": f"pred_pixels_plume > {PAPER_TILE_ACTIVE_PIXEL_THRESHOLD}",
            "F1_strong_fraction": f1_strong,
            "F1_strong_percent": _percent(f1_strong),
            "F1_weak_fraction": f1_weak,
            "F1_weak_percent": _percent(f1_weak),
            "FPR_by_tile_fraction": fpr_by_tile,
            "FPR_by_tile_percent": _percent(fpr_by_tile),
            "AUPRC_fraction": None if auprc is None else float(auprc),
            "AUPRC_percent": None if auprc is None else _percent(auprc),
        },
        "figure7_single_run": {
            "captured_plume_rule": "tile predicted positive and thresholded prediction overlaps the ground truth by at least 1 pixel",
            "plumes_captured_by_event_size": _compute_capture_rate_by_event_size(plume_tiles),
            "FPR_on_no_plume_tiles_fraction": fpr_by_tile,
            "FPR_on_no_plume_tiles_percent": _percent(fpr_by_tile),
        },
        "dataset_counts": {
            "num_tiles_total": int(len(merged)),
            "num_tiles_no_plume": int((~merged["has_plume_meta"]).sum()),
            "num_tiles_with_plume": int(len(plume_tiles)),
            "num_tiles_strong": int(len(strong_tiles)),
            "num_tiles_weak": int(len(weak_tiles)),
            "easy_hard_counts_in_results": {
                "easy": int((plume_tiles["difficulty"] == "easy").sum()),
                "hard": int((plume_tiles["difficulty"] == "hard").sum()),
            },
            "easy_vs_strong_crosstab": {
                str(row_label): {str(col_label): int(value) for col_label, value in row.items()}
                for row_label, row in crosstab.to_dict(orient="index").items()
            },
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained STARCOP checkpoint on the test set.")
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Hydra run directory, e.g. experiments/HyperSTARCOP_magic_rgb/2026-03-20_21-39",
    )
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="Checkpoint to evaluate. Defaults to <run-dir>/final_checkpoint_model.ckpt",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Config to load. Defaults to <run-dir>/.hydra/config.yaml",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Optional override for cfg.dataset.root_folder",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Where to save results.csv and results_agg.json. Defaults to <run-dir>/test_results_local",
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
        default=True,
        help="Save per-sample PNG plots into output_dir/images (default: enabled; use --no-save-plots to skip)",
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
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def evaluate_run(
    run_dir: str | Path,
    ckpt_path: str | Path | None = None,
    config_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    num_workers: int | None = None,
    device: str | torch.device = "auto",
    save_plots: bool = True,
    verbose: bool = False,
    weights_only: bool = False,
    paper_qplume_threshold: float = 1000.0,
):
    run_dir = Path(run_dir).resolve()
    config_path = Path(config_path).resolve() if config_path else run_dir / ".hydra" / "config.yaml"
    ckpt_path = Path(ckpt_path).resolve() if ckpt_path else run_dir / "final_checkpoint_model.ckpt"
    output_dir = Path(output_dir).resolve() if output_dir else run_dir / "test_results_local"

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg = OmegaConf.load(config_path)

    if dataset_root is not None:
        cfg.dataset.root_folder = str(dataset_root)

    if num_workers is not None:
        cfg.dataloader.num_workers = num_workers

    dataset_root = Path(cfg.dataset.root_folder).resolve()
    test_csv = dataset_root / "test.csv"
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if not test_csv.exists():
        raise FileNotFoundError(f"Expected test.csv not found: {test_csv}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if save_plots:
        (output_dir / "images").mkdir(parents=True, exist_ok=True)

    dm = Permian2019DataModule(cfg)
    dm.prepare_data()

    # STARCOP checkpoints save Hydra/OmegaConf objects inside the checkpoint
    # metadata, so with newer PyTorch versions they need full checkpoint loading
    # unless the caller explicitly requests weights-only behavior.
    model = ModelModule.load_from_checkpoint(
        str(ckpt_path),
        settings=cfg,
        weights_only=weights_only,
    )
    resolved_device = device if isinstance(device, torch.device) else resolve_device(str(device))
    model = model.to(resolved_device).eval()

    products_plot = cfg.products_plot if save_plots else []
    metrics_per_id, metrics = run_validation(
        model,
        dm.test_plot_dataloader(batch_size=1, num_workers=cfg.dataloader.num_workers),
        products_plot=products_plot,
        verbose=verbose,
        show_plots=False,
        skip_saving_plots=not save_plots,
        path_save_results=str(output_dir),
    )

    paper_metrics = _compute_paper_metrics(
        metrics_per_id=metrics_per_id,
        dataset_root=dataset_root,
        qplume_threshold=paper_qplume_threshold,
        auprc=float(metrics["auprc"]),
    )
    table_metrics = paper_metrics["table2_or_table1_single_run"]
    figure7_metrics = paper_metrics["figure7_single_run"]

    results_agg_path = output_dir / "results_agg.json"
    if results_agg_path.exists():
        results_agg = json.loads(results_agg_path.read_text())
        results_agg["paper_metrics"] = paper_metrics
        results_agg["paper_f1_strong"] = table_metrics["F1_strong_fraction"]
        results_agg["paper_f1_weak"] = table_metrics["F1_weak_fraction"]
        results_agg["paper_FPR_by_tile"] = table_metrics["FPR_by_tile_fraction"]
        results_agg["paper_AUPRC"] = table_metrics["AUPRC_fraction"]
        results_agg_path.write_text(json.dumps(results_agg, indent=2))

    paper_results_path = output_dir / "paper_results.json"
    paper_results_path.write_text(json.dumps(paper_metrics, indent=2))

    summary = {
        "checkpoint": str(ckpt_path),
        "config": str(config_path),
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "num_test_samples": int(metrics_per_id.shape[0]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1score": float(metrics["f1score"]),
        "auprc": float(metrics["auprc"]),
        "iou": float(metrics["iou"]),
        "accuracy": float(metrics["accuracy"]),
        "classification_f1score": float(metrics["classification_f1score"]),
        "classification_accuracy": float(metrics["classification_accuracy"]),
        "FPR_no_plume": float(metrics["FPR_no_plume"]),
        "paper_f1_strong": float(table_metrics["F1_strong_fraction"]),
        "paper_f1_weak": float(table_metrics["F1_weak_fraction"]),
        "paper_FPR_by_tile": float(table_metrics["FPR_by_tile_fraction"]),
        "paper_AUPRC": float(table_metrics["AUPRC_fraction"]),
        "paper_FPR_no_plume_tiles": float(figure7_metrics["FPR_on_no_plume_tiles_fraction"]),
    }

    return {
        "summary": summary,
        "paper_metrics": paper_metrics,
        "results_agg_path": str(results_agg_path),
        "paper_results_path": str(paper_results_path),
    }


def main():
    args = parse_args()
    result = evaluate_run(
        run_dir=args.run_dir,
        ckpt_path=args.ckpt_path,
        config_path=args.config_path,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        device=args.device,
        save_plots=args.save_plots,
        verbose=args.verbose,
        weights_only=args.weights_only,
        paper_qplume_threshold=args.paper_qplume_threshold,
    )
    summary = result["summary"]
    paper_results_path = Path(result["paper_results_path"])

    print(json.dumps(summary, indent=2))
    print(f"Saved results to: {summary['output_dir']}")
    if args.save_plots:
        print(f"Saved per-sample plots to: {Path(summary['output_dir']) / 'images'}")
    print(f"Saved paper-style metrics to: {paper_results_path}")


if __name__ == "__main__":
    main()
