"""Evaluate Merlin on the VerSe19 reference-mask crops on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "outputs/merlin-verse19-muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/merlin:/opt/tianyi/merlin/deps:/opt/tianyi/transformers-4.57:"
        "/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/voxtell"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.verse19_merlin.evaluate",
            "--work-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
