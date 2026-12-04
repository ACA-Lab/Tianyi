"""Generate and score the 15 LibriSpeech-conditioned Wan2.2 clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(output, model, *, fixtures=None, muxed_audio=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    model = ROOT / "tianyi/models" / model / "run.sh"
    fixture_args = ["--fixtures", fixtures] if fixtures else []
    score_args = ["--muxed-audio"] if muxed_audio else []
    for command in (
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            *fixture_args,
        ],
        [model, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "a100-cu124-syncnet",
            "/usr/bin/python3",
            "-m",
            "evaluation.wan_s2v_syncnet._score",
            *fixture_args,
            *score_args,
        ],
    ):
        subprocess.run(command, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/wan22_s2v_14b_q6_k")
    )
    evaluate(parser.parse_args().output_dir, "wan22_s2v_14b_q6_k")


if __name__ == "__main__":
    main()
