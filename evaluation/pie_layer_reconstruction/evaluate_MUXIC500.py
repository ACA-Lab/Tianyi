"""Measure four-layer reconstruction on 100 PIE-Bench source images on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen_image_layered",), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "pie100_layers_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [runner, "--cpu", "-m", "evaluation.pie_layer_reconstruction.prepare"],
            env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data"},
            check=True,
        )
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.pie_layer_reconstruction.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
