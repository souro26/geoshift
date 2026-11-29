"""Export a few real held-out Africa sample images for one-click UI testing."""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from geoshift.data.geode import GeoDEStream

DEFAULT_MANIFEST = Path("data/manifests/geographic/heldout_Africa.csv")
DEFAULT_OUTPUT_DIR = Path("assets/samples")
DEFAULT_REVISION = "acbae31823b22f84c3bbb11585d37d50aabaac44"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save a small set of held-out Africa images for the web UI."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    df = pd.read_csv(args.manifest)
    test_df = df[df["split"] == "test"].sort_values("source_index")

    # Pick the earliest-appearing distinct classes in the stream so export stays fast
    first_per_class = (
        test_df.drop_duplicates(subset=["label"], keep="first")
        .sort_values("source_index")
        .head(args.num_classes)
    )

    targets = {
        int(row["source_index"]): {
            "label": str(row["label"]),
            "region": str(row["region"]),
            "country": str(row["country"]),
        }
        for _, row in first_per_class.iterrows()
    }
    max_index = max(targets.keys())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stream = GeoDEStream(split="train", revision=args.revision, metadata_only=False)

    saved_samples: list[dict] = []
    for sample in stream:
        idx = int(sample.source_index)
        if idx in targets:
            meta = targets[idx]
            filename = f"{meta['label']}_{idx}.jpg"
            out_path = args.output_dir / filename
            img = sample.image.convert("RGB")
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            img.save(out_path, format="JPEG", quality=85)
            saved_samples.append(
                {
                    "filename": filename,
                    "true_label": meta["label"],
                    "region": meta["region"],
                    "country": meta["country"],
                    "source_index": idx,
                }
            )
            print(f"Saved {out_path} ({meta['label']} | {meta['country']})")

        if idx >= max_index:
            break

    manifest_path = args.output_dir / "samples.json"
    manifest_path.write_text(json.dumps(saved_samples, indent=2), encoding="utf-8")
    print(f"Saved {len(saved_samples)} demo samples to {manifest_path}")


if __name__ == "__main__":
    main()