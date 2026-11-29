"""Evaluate calibration (temperature scaling) and selective prediction across folds."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from geoshift.config import load_config, project_path
from geoshift.evaluation import (
    DEFAULT_COVERAGES,
    apply_temperature,
    compute_brier_score,
    compute_expected_calibration_error,
    compute_negative_log_likelihood,
    compute_selective_prediction_curve,
    evaluate_selective_prediction_thresholds,
    fit_temperature,
)

_DATA_CONFIG = load_config("data.yml")
_PATH_CONFIG = load_config("paths.yml")
_EVALUATION_CONFIG = load_config("evaluation.yml")
_ANALYSIS_CONFIG = _EVALUATION_CONFIG["analysis"]
ALL_REGIONS = tuple(_DATA_CONFIG["dataset"]["regions"])
DEFAULT_EXPERIMENT_DIR = project_path(_PATH_CONFIG["outputs"]["experiments"]) / (
    f"linear_probe_{_ANALYSIS_CONFIG['experiment_backbone']}"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for reliability evaluation."""

    parser = argparse.ArgumentParser(
        description="Run temperature scaling and selective prediction on saved fold logits."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_DIR,
        help="Experiment directory containing heldout_<Region>/logits_and_head.pt.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=_EVALUATION_CONFIG["calibration"]["n_bins"],
        help="Number of confidence bins for ECE.",
    )
    return parser.parse_args()


def _calibration_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int,
) -> dict[str, float]:
    probs = F.softmax(logits.float(), dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()
    return {
        "ece": round(compute_expected_calibration_error(probs, y_true, n_bins=n_bins), 6),
        "brier": round(compute_brier_score(probs, y_true), 6),
        "nll": round(compute_negative_log_likelihood(logits, labels), 6),
    }


def _mean_optional(values: list[float | None]) -> float | None:
    if any(value is None for value in values):
        return None
    return round(float(np.mean(values)), 6)


def _format_optional(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def _format_percentage(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "n/a"


def main() -> None:
    args = parse_args()

    if not args.experiment_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {args.experiment_dir}")

    print("GeoShift | Calibration & Selective Prediction (Phase 4)")
    print(f"Experiment: {args.experiment_dir}\n")

    fold_summaries: list[dict] = []

    for region in ALL_REGIONS:
        fold_dir = args.experiment_dir / f"heldout_{region}"
        logits_path = fold_dir / "logits_and_head.pt"
        if not logits_path.exists():
            raise FileNotFoundError(f"Missing saved logits: {logits_path}")

        payload = torch.load(logits_path, map_location="cpu", weights_only=True)
        val_logits = payload["val_logits"].float()
        val_labels = payload["val_labels"].long()
        test_logits = payload["test_logits"].float()
        test_labels = payload["test_labels"].long()

        temperature = fit_temperature(val_logits, val_labels)

        val_before = _calibration_metrics(val_logits, val_labels, n_bins=args.n_bins)
        scaled_val_logits = apply_temperature(val_logits, temperature)
        val_after = _calibration_metrics(
            scaled_val_logits,
            val_labels,
            n_bins=args.n_bins,
        )
        id_curve = compute_selective_prediction_curve(
            F.softmax(scaled_val_logits, dim=1).cpu().numpy(),
            val_labels.cpu().numpy(),
            coverages=DEFAULT_COVERAGES,
        )

        ood_before = _calibration_metrics(test_logits, test_labels, n_bins=args.n_bins)
        scaled_test_logits = apply_temperature(test_logits, temperature)
        ood_after = _calibration_metrics(scaled_test_logits, test_labels, n_bins=args.n_bins)

        scaled_test_probs = F.softmax(scaled_test_logits, dim=1).cpu().numpy()
        ood_curve = evaluate_selective_prediction_thresholds(
            scaled_test_probs,
            test_labels.cpu().numpy(),
            calibration_curve=id_curve,
        )

        acc_by_cov = {
            f"{int(round(point['target_coverage'] * 100))}%": point["accuracy"]
            for point in ood_curve
        }

        fold_report = {
            "heldout_region": region,
            "temperature": round(temperature, 6),
            "threshold_source": "in_distribution_validation",
            "in_dist_val_before": val_before,
            "in_dist_val_after": val_after,
            "id_selective_prediction": id_curve,
            "ood_test_before": ood_before,
            "ood_test_after": ood_after,
            "ood_selective_prediction": ood_curve,
        }

        with (fold_dir / "reliability.json").open("w", encoding="utf-8") as file:
            json.dump(fold_report, file, indent=2)

        fold_summaries.append(
            {
                "region": region,
                "temperature": round(temperature, 4),
                "ood_ece_before": ood_before["ece"],
                "ood_ece_after": ood_after["ece"],
                "ood_nll_before": ood_before["nll"],
                "ood_nll_after": ood_after["nll"],
                "ood_brier_before": ood_before["brier"],
                "ood_brier_after": ood_after["brier"],
                "acc_at_100": acc_by_cov["100%"],
                "acc_at_90": acc_by_cov["90%"],
                "acc_at_80": acc_by_cov["80%"],
                "coverage_at_100": next(
                    point["actual_coverage"]
                    for point in ood_curve
                    if point["target_coverage"] == 1.0
                ),
                "coverage_at_90": next(
                    point["actual_coverage"]
                    for point in ood_curve
                    if point["target_coverage"] == 0.9
                ),
                "coverage_at_80": next(
                    point["actual_coverage"]
                    for point in ood_curve
                    if point["target_coverage"] == 0.8
                ),
            }
        )

        print(
            f"{region:14} | T={temperature:.3f} | "
            f"OOD ECE: {ood_before['ece']:.4f} -> {ood_after['ece']:.4f} | "
            f"OOD Acc @100%/90%/80%: "
            f"{_format_optional(acc_by_cov['100%'])} / "
            f"{_format_optional(acc_by_cov['90%'])} / "
            f"{_format_optional(acc_by_cov['80%'])}"
        )

    summary = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "experiment_dir": str(args.experiment_dir),
        "n_bins": args.n_bins,
        "mean_ood_ece_before": round(
            float(np.mean([f["ood_ece_before"] for f in fold_summaries])), 6
        ),
        "mean_ood_ece_after": round(
            float(np.mean([f["ood_ece_after"] for f in fold_summaries])), 6
        ),
        "mean_ood_nll_before": round(
            float(np.mean([f["ood_nll_before"] for f in fold_summaries])), 6
        ),
        "mean_ood_nll_after": round(
            float(np.mean([f["ood_nll_after"] for f in fold_summaries])), 6
        ),
        "mean_acc_at_100": _mean_optional(
            [f["acc_at_100"] for f in fold_summaries]
        ),
        "mean_acc_at_90": _mean_optional(
            [f["acc_at_90"] for f in fold_summaries]
        ),
        "mean_acc_at_80": _mean_optional(
            [f["acc_at_80"] for f in fold_summaries]
        ),
        "mean_ood_coverage_at_100": _mean_optional(
            [f["coverage_at_100"] for f in fold_summaries]
        ),
        "mean_ood_coverage_at_90": _mean_optional(
            [f["coverage_at_90"] for f in fold_summaries]
        ),
        "mean_ood_coverage_at_80": _mean_optional(
            [f["coverage_at_80"] for f in fold_summaries]
        ),
        "folds": fold_summaries,
    }

    summary_path = args.experiment_dir / "reliability_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nRELIABILITY SUMMARY")
    print(
        f"Mean OOD ECE:  {summary['mean_ood_ece_before']:.4f} -> "
        f"{summary['mean_ood_ece_after']:.4f}"
    )
    print(
        f"Mean OOD NLL:  {summary['mean_ood_nll_before']:.4f} -> "
        f"{summary['mean_ood_nll_after']:.4f}"
    )
    print(
        f"Mean OOD Acc:  @100%={_format_optional(summary['mean_acc_at_100'])} | "
        f"@90%={_format_optional(summary['mean_acc_at_90'])} | "
        f"@80%={_format_optional(summary['mean_acc_at_80'])}"
    )
    print(
        "Mean realized OOD coverage at those ID targets: "
        f"@100%={_format_percentage(summary['mean_ood_coverage_at_100'])} | "
        f"@90%={_format_percentage(summary['mean_ood_coverage_at_90'])} | "
        f"@80%={_format_percentage(summary['mean_ood_coverage_at_80'])}"
    )
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()