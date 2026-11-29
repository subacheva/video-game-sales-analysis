"""Download the pinned, original Kaggle CSV without requiring an API token."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/rush4ratio/video-game-sales-with-ratings"
EXPECTED_SHA256 = "4ad802a9e51792e7a96b84da4501e5f64c97484d937ede9441d2e1145c1d7b03"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download again and verify the checksum")
    args = parser.parse_args()
    destination = ROOT / "data/raw/video_game_sales.csv"
    if destination.exists() and not args.force:
        payload = destination.read_bytes()
        archive_name = "Video_Games_Sales_as_at_22_Dec_2016.csv"
    else:
        request = Request(DOWNLOAD_URL, headers={"User-Agent": "video-game-sales-analysis/1.0"})
        with urlopen(request, timeout=120) as response:
            archive = ZipFile(BytesIO(response.read()))
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected one CSV in the Kaggle archive; found {names}")
        archive_name = names[0]
        payload = archive.read(archive_name)
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != EXPECTED_SHA256:
        raise ValueError("The source CSV has changed. Review the new dataset before updating its pinned SHA256.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    metadata_path = ROOT / "data/source.json"
    if not metadata_path.exists():
        metadata = {
            "dataset": "Video Game Sales with Ratings",
            "author": "Rush Kirubi (rush4ratio)",
            "kaggle_url": DATASET_URL,
            "download_url": DOWNLOAD_URL,
            "original_filename": archive_name,
            "snapshot_date": "2016-12-22",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": checksum,
            "size_bytes": len(payload),
            "license_as_listed_on_kaggle": "Unknown",
            "sources_as_described_by_author": ["VGChartz", "Metacritic"],
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified: {destination} (SHA256 {checksum})")


if __name__ == "__main__":
    main()
