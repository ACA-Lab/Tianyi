"""Evaluate ZenCtrl identity retrieval on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/zenctrl-gso30/muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/zenctrl:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35:"
            "/opt/tianyi/transformers-4.53:/opt/tianyi/peft-0.19:"
            "/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/lucidfusion/deps"
        ),
    }
    command = [ROOT / "scripts/run_muxic500.sh"]
    if args.score_only:
        command.append("--cpu")
    command.extend(
        ["-m", "evaluation.zenctrl_gso30.evaluate", "--work-dir", "/outputs"]
    )
    if args.score_only:
        command.append("--score-only")
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
