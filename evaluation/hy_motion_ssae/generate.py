"""Generate the 100 motions in the six-category SSAE subset."""

import argparse
import json
import random
from pathlib import Path
from urllib.request import urlopen

from tianyi.models.hy_motion_1_0.infer import generate, load_model

DATA = "https://raw.githubusercontent.com/Tencent-Hunyuan/HY-Motion-1.0/c71ea6c694d8f221c742ff435d9447fa88f91707/ssae/ssae_prompts"
QUOTAS = {
    "daily": 17,
    "fitness": 20,
    "game": 17,
    "locomotion": 17,
    "social": 15,
    "sports": 14,
}


def examples():
    rows = []
    for category, count in QUOTAS.items():
        with urlopen(f"{DATA}/{category}.jsonl?download=1") as stream:
            population = [json.loads(line) for line in stream if line.strip()]
        rows.extend(random.Random(f"20261118:{category}").sample(population, count))
    return rows


def main(load_pipeline=None, *, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    rows = examples()
    (output / "examples.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    pipeline = load_pipeline() if load_pipeline else load_model(device)
    for row in rows:
        generate(pipeline, row["prompt"], 42, output / "motions", row["idx"])


if __name__ == "__main__":
    main()
