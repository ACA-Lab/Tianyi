"""Run and score the Obscura Remova author demo on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.obscura_remova_demo.evaluate import download

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/obscura_remova/demo-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    download(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluate = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.obscura_remova_demo.evaluate",
    ]
    if not args.score_only:
        subprocess.run(
            [*evaluate, "prepare", "--work-dir", "/outputs"], check=True, env=env
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/obscura_remova/run.sh",
                "--guide-dir",
                "/outputs/guide",
                "--prompt",
                "Remove the window curtains from the foreground.",
                "--seed",
                "42",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run([*evaluate, "score", "--work-dir", "/outputs"], check=True, env=env)


if __name__ == "__main__":
    main()
