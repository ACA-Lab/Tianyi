"""Measure BrickGPT structure validity and connectivity on 25 test captions."""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download

from evaluation.stable_text2brick.score import connectivity_rate
from tianyi.models.brickgpt.infer import generate, load_model

DATASET = "AvaLovelace/StableText2Brick"
REVISION = "fd4c7b12cf925325665b7d1117615a18f1296b7a"
TEST_PARQUET = "data/test-00000-of-00001.parquet"


def test_captions():
    path = hf_hub_download(
        DATASET, TEST_PARQUET, repo_type="dataset", revision=REVISION
    )
    rows = parquet.read_table(path, columns=["structure_id", "captions"]).to_pylist()
    indices = random.Random(42).sample(range(len(rows) * 5), 250)
    for index in indices[:25]:
        row_index, caption_index = divmod(index, 5)
        row = rows[row_index]
        yield row["structure_id"], row["captions"][caption_index]


def main(*, device=None, generate_fn=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/stable_text2brick")
    )
    output = parser.parse_args().output_dir
    captions = list(test_captions())
    model = load_model(device=device)
    scores = []
    for position, (structure_id, prompt) in enumerate(captions):
        seed = 42 + position
        bricks = generate_fn(model, prompt, seed, output / f"sample_{position:04d}")
        valid = bool(len(bricks)) and not (
            bricks.has_out_of_bounds_bricks()
            or bricks.has_collisions()
            or bricks.has_floating_bricks()
        )
        scores.append(
            {
                "structure_id": structure_id,
                "seed": seed,
                "brick_count": len(bricks),
                "valid": valid,
                "connected": valid and bool(bricks.is_connected()),
            }
        )
    metrics = {
        "metric": "StableText2Brick test25 connectivity",
        "value": connectivity_rate(scores),
        "valid_structure_rate": sum(row["valid"] for row in scores) / len(scores),
        "samples": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
