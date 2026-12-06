"""Run the Shapes3D Inception Score evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "scoresdeve_ema_shapes3d64"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "inception-score-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    for shard, seed in enumerate((59500, 59550)):
        subprocess.run(
            [
                launcher,
                "--seed",
                str(seed),
                "--count",
                "50",
                "--output-dir",
                f"/outputs/generated/{shard}",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--shapes3d",
            "-c",
            "import torch_mlu; from evaluation.inception_score._score import main; main('mlu:0')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
