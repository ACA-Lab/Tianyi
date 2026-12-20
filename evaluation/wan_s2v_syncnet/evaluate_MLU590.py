"""Generate and score the 15 fixed Wan2.2 speech-conditioned clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "wan22_s2v_14b_q6_k"


def evaluate(
    model, description, *, fixtures=None, muxed_audio=False, scorer="--wan-s2v-score"
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", choices=(model,), default=model)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model) / "syncnet-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    fixture_args = ["--fixtures", fixtures] if fixtures else []
    score_args = ["--muxed-audio"] if muxed_audio else []
    for command in (
        [
            container,
            "--vbench-cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            *fixture_args,
            "--ffmpeg",
            "/opt/tianyi/ffmpeg42/bin/ffmpeg",
        ],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [
            container,
            scorer,
            "-m",
            "evaluation.wan_s2v_syncnet._score_MLU590",
            *fixture_args,
            *score_args,
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    evaluate(MODEL, __doc__)
