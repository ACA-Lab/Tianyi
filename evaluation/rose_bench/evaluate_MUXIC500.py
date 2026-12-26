"""Generate and score the 60 ROSE-Bench windows on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/rose/bench-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/rose:/opt/tianyi/rose/deps:/opt/tianyi/diffusers-0.35:"
            "/opt/tianyi/transformers-4.53:/opt/tianyi/transformers-4.51:"
            "/opt/tianyi/gigatime/deps:/opt/tianyi/vace-preview:/opt/tianyi/apple-sharp/deps:/opt/tianyi/da3"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.rose_bench.evaluate",
            "--work-dir",
            "/outputs",
            "--device",
            "cpu",
            *(["--score-only"] if args.score_only else []),
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
