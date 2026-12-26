"""Generate the 100 frozen CREMA-D test clips and score them on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("latentsync", "latentsync_chunyu_li"), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "cremad-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    for command in (
        [
            launcher,
            "--vbench-cpu",
            "-m",
            "evaluation.cremad_syncnet.prepare",
            "--ffmpeg",
            "/opt/tianyi/ffmpeg44/bin/ffmpeg",
        ],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [launcher, "--latentsync", "-m", "evaluation.cremad_syncnet._score_MLU590"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
