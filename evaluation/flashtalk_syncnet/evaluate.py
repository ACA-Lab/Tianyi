"""Run FlashTalk on the 15 frozen LibriSpeech windows and score their audio sync."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = "evaluation/flashtalk_syncnet/fixtures.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/soulx_flashtalk")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    model = ROOT / "tianyi/models/soulx_flashtalk/run.sh"
    for command in (
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--fixtures",
            FIXTURES,
        ],
        [model, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "a100-cu124-syncnet",
            "/usr/bin/python3",
            "-m",
            "evaluation.wan_s2v_syncnet._score",
            "--fixtures",
            FIXTURES,
            "--muxed-audio",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
