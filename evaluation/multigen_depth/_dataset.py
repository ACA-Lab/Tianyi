"""Fetch the 50 frozen MultiGen depth maps through the Hugging Face Dataset Viewer."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CONFIG = Path(__file__).with_name("fixture.json")
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def prepare(output):
    fixture = json.loads(CONFIG.read_text())
    dataset = fixture["dataset"]
    depth_hashes = fixture["depth_sha256"]
    response = requests.get(
        ROWS_URL,
        params={
            "dataset": dataset["repo_id"],
            "config": "default",
            "split": "validation",
            "offset": 0,
            "length": len(depth_hashes),
        },
        timeout=60,
    )
    response.raise_for_status()
    rows = response.json()["rows"]
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        index, row = item
        depth_url = row["row"]["control_depth"]["src"]
        if row["row_idx"] != index or f"/--/{dataset['revision']}/--/" not in depth_url:
            raise ValueError(
                f"Dataset Viewer row {index} differs from the frozen revision"
            )
        response = requests.get(depth_url, timeout=60)
        response.raise_for_status()
        data = response.content
        if hashlib.sha256(data).hexdigest() != depth_hashes[index]:
            raise ValueError(f"Depth map differs from the frozen row {index}")
        image = inputs / f"{index:05d}.jpg"
        image.write_bytes(data)
        return {
            "image": str(image),
            "prompt": row["row"]["text"],
            "seed": fixture["seed"],
            "output": str(output / "images" / f"{index:05d}"),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(fetch, enumerate(rows)))
    if len(records) != len(depth_hashes):
        raise ValueError(f"Expected {len(depth_hashes)} depth maps, got {len(records)}")
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
