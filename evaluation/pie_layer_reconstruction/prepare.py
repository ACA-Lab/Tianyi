"""Prepare the 100 archived source images from PIE-Bench++'s original split."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def prepare(output):
    parquet = hf_hub_download(
        "UB-CVML-Group/PIE_Bench_pp",
        filename="0_random_140/V1-00000-of-00001.parquet",
        revision="734a53b065f9e7140489558c5d0633b241c58b24",
        repo_type="dataset",
    )
    data = pq.read_table(parquet, columns=["id", "image"]).to_pylist()
    photos = {row["id"]: row["image"]["bytes"] for row in data}
    fixtures = Path(__file__).with_name("images.jsonl")
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, line in enumerate(fixtures.read_text().splitlines()):
        row = json.loads(line)
        sample = row["id"]
        image = photos[sample]
        if hashlib.sha256(image).hexdigest() != row["sha256"]:
            raise ValueError(
                f"PIE-Bench input {sample} differs from the archived source image"
            )
        destination = inputs / f"{sample}.jpg"
        destination.write_bytes(image)
        requests.append(
            {
                "image": str(destination),
                "seed": 42 + position,
                "output": str(output / "layers" / sample),
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
