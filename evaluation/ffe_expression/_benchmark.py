"""Prepare the archived 50-image FFE-Bench human split subset."""

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = {
    "repo_id": "PixelSmile/FFE-Bench",
    "repo_type": "dataset",
    "revision": "74d3312aee2e0bb44b89bf376374a6f7d024ddda",
    "filename": "data/human-00000-of-00001.parquet",
}
DATASET_SHA256 = "1cc2cfae6447c6d20bd3d563d5e6e1edfad5f89ab3b295a622624b06aca69e8b"
DIMENSIONS = ["Prompt Compliance", "Visual Naturalness", "Physical & Detail Integrity"]


def prepare(count, output):
    source = Path(hf_hub_download(**DATASET))
    if hashlib.sha256(source.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("FFE-Bench parquet differs from the evaluated release")
    rows = pq.read_table(
        source, columns=["image", "prompt", "target_expression"]
    ).to_pylist()
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as stream:
        for index, row in enumerate(rows[: 2 * count : 2]):
            sample_id = f"imgedit-m1548-expression-{index + 1:03d}"
            raw = row["image"]["bytes"]
            image = inputs / f"{sample_id}.jpg"
            image.write_bytes(raw)
            request = {
                "sample_id": sample_id,
                "edit_type": "expression",
                "image": str(image),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "prompt": row["prompt"],
                "expression": row["target_expression"],
                "scale": 1.0,
                "seed": 42 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            stream.write(json.dumps(request) + "\n")
    prompts = json.loads(Path(__file__).with_name("judge_prompts.json").read_text())
    rubrics = {"expression": {"labels": DIMENSIONS, "text": prompts["expression"]}}
    (output / "rubrics.json").write_text(json.dumps(rubrics))


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
