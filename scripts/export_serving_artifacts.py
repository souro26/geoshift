"""Export minimal linear heads and validation thresholds for inference."""

import argparse
import json
from pathlib import Path

import torch

from geoshift.config import load_config, project_path

_PATH_CONFIG = load_config("paths.yml")
_MODEL_CONFIG = load_config("models.yml")
_INFERENCE_CONFIG = load_config("inference.yml")
_EVALUATION_CONFIG = load_config("evaluation.yml")
_EXPERIMENTS_DIR = project_path(_PATH_CONFIG["outputs"]["experiments"])
_SERVING_DIR = project_path(_PATH_CONFIG["models"]["serving"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export lightweight serving artifacts from trained folds."
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=_MODEL_CONFIG["supported_backbones"],
        default=[_EVALUATION_CONFIG["analysis"]["experiment_backbone"]],
    )
    parser.add_argument(
        "--region",
        default=_INFERENCE_CONFIG["heldout_region"],
        help="Held-out region to export.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=_EXPERIMENTS_DIR,
        help="Parent directory containing linear_probe_<backbone> experiments.",
    )
    parser.add_argument(
        "--serving-dir",
        type=Path,
        default=_SERVING_DIR,
        help="Destination root for minimal serving artifacts.",
    )
    return parser.parse_args()


def _export_fold(
    backbone: str,
    region: str,
    experiments_dir: Path,
    serving_dir: Path,
) -> Path:
    fold_name = f"heldout_{region}"
    source_fold = experiments_dir / f"linear_probe_{backbone}" / fold_name
    checkpoint_path = source_fold / "logits_and_head.pt"
    reliability_path = source_fold / "reliability.json"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing trained fold checkpoint: {checkpoint_path}")
    if not reliability_path.is_file():
        raise FileNotFoundError(
            f"Missing reliability metadata; run reliability evaluation first: "
            f"{reliability_path}"
        )

    reliability = json.loads(reliability_path.read_text(encoding="utf-8"))
    if reliability.get("threshold_source") != "in_distribution_validation":
        raise ValueError(
            f"Thresholds in {reliability_path} are not sourced from "
            "in-distribution validation; rerun reliability evaluation."
        )
    if not reliability.get("id_selective_prediction"):
        raise ValueError(
            f"ID validation thresholds are missing from {reliability_path}."
        )
    id_thresholds = [
        {
            "target_coverage": float(point["target_coverage"]),
            "confidence_threshold": float(point["confidence_threshold"]),
        }
        for point in reliability["id_selective_prediction"]
    ]

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    required_keys = {"head_state_dict", "class_names"}
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        raise ValueError(
            f"Fold checkpoint {checkpoint_path} is missing: "
            f"{', '.join(sorted(missing_keys))}"
        )

    destination = serving_dir / backbone / fold_name
    destination.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": backbone,
            "head_state_dict": checkpoint["head_state_dict"],
            "class_names": checkpoint["class_names"],
        },
        destination / "head.pt",
    )
    (destination / "reliability.json").write_text(
        json.dumps(
            {
                "backbone": backbone,
                "heldout_region": region,
                "temperature": float(reliability["temperature"]),
                "threshold_source": "in_distribution_validation",
                "id_selective_prediction": id_thresholds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    args = parse_args()
    for backbone in args.backbones:
        destination = _export_fold(
            backbone=backbone,
            region=args.region,
            experiments_dir=args.experiments_dir,
            serving_dir=args.serving_dir,
        )
        head_size = (destination / "head.pt").stat().st_size
        reliability_size = (destination / "reliability.json").stat().st_size
        print(
            f"Exported {backbone} / {args.region}: {destination} "
            f"(head {head_size:,} bytes, reliability {reliability_size:,} bytes)"
        )


if __name__ == "__main__":
    main()
