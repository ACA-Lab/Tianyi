"""Generate and score the 15 fixed Wan2.2 speech-conditioned clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "wan22_s2v_14b_q6_k"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), default=MODEL)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model) / "syncnet-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    for command in (
        [
            container,
            "--vbench-cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--ffmpeg",
            "/opt/tianyi/ffmpeg42/bin/ffmpeg",
        ],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [
            container,
            "--wan-s2v-score",
            "-m",
            "evaluation.wan_s2v_syncnet._score_MLU590",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
