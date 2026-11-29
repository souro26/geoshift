"""Download 4 non-dataset everyday photos from Wikimedia Commons for the demo UI."""

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

SAMPLES_DIR = Path("assets/samples")

COMMONS_SAMPLES = [
    ("bicycle_web.jpg", "Huffy_racing_bicycle.jpg", "bicycle"),
    ("bus_web.jpg", "Renault-Karosa_Citybus.jpg", "bus"),
    ("dog_web.jpg", "Golden_Retriever_3450.JPG", "dog"),
    ("chair_web.jpg", "Kamagong_(Ironwood)_Chair.jpg", "chair"),
]


def _download_commons_image(commons_filename: str, dest: Path) -> None:
    encoded = urllib.parse.quote(commons_filename)
    url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}?width=512"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "GeoShiftDemo/0.3 (https://github.com/souro26/geoshift)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    img.save(dest, format="JPEG", quality=85)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SAMPLES_DIR / "samples.json"

    existing: list[dict] = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    by_filename = {item["filename"]: item for item in existing}

    for out_name, commons_name, label in COMMONS_SAMPLES:
        dest = SAMPLES_DIR / out_name
        _download_commons_image(commons_name, dest)
        by_filename[out_name] = {
            "filename": out_name,
            "true_label": label,
            "source": "Wikimedia Commons",
        }
        print(f"Saved {dest} ({label})")

    merged = list(by_filename.values())
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Updated {manifest_path} with {len(merged)} total sample photos.")


if __name__ == "__main__":
    main()