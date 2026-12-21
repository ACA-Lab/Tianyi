"""Evaluate 3DTopia Stage 1 on 25 GPT-Eval3D prompts with 48 views each."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.gpteval3d.evaluate import ROOT, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("three_d_topia",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/three_d_topia/gpteval3d"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as stream:
        for row in requests():
            print(json.dumps({**row, "seed": 0}), file=stream)

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/3dtopia-stage1/deps:/opt/tianyi/hairfastgan/openai-clip"
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.gpteval3d_3dtopia.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
