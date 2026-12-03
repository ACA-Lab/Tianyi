"""Select the recorded 50 noisy 256-pixel RGB blocks from the SIDD validation LMDB."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import lmdb
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

SOURCE = {
    "repo_id": "talib-sid/sidd-val",
    "repo_type": "dataset",
    "revision": "b605bddcce95c3c537a58b51128bdcd00b583778",
    "filename": "val/input_crops.lmdb/data.mdb",
}
INSTRUCTION = "Remove image noise while preserving the original scene and details."


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["adjust"]
    rubric = judge_prompt(
        original, json.loads((ROOT / "response_schema.json").read_text())
    )
    (output / "rubrics.json").write_text(json.dumps({"adjust": rubric}))
    database = hf_hub_download(**SOURCE)
    with (
        lmdb.open(database, subdir=False, readonly=True, lock=False) as env,
        env.begin() as tx,
        (output / "requests.jsonl").open("w") as requests_file,
    ):
        keys = list(tx.cursor().iternext(values=False))
        positions = np.linspace(0, len(keys) - 1, 100, dtype=int)[:count]
        for index, position in enumerate(positions):
            sample = f"sidd-{index:03d}"
            path = inputs / f"{sample}.png"
            with Image.open(io.BytesIO(tx.get(keys[position]))) as image:
                image.convert("RGB").save(path)
            request = {
                "sample_id": sample,
                "edit_type": "adjust",
                "seed": 42 + index,
                "prompt": INSTRUCTION,
                "image": str(path),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "output": str(output / "images" / f"{sample}.png"),
            }
            requests_file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
