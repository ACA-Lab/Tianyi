"""Run Morphic interpolation on four C500s and score the 15 frozen Kubric clips."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.kubric_interpolation.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/morphic_frames_to_video/kubric15"),
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "--bash",
        "-c",
        'PATH="/opt/tianyi/ffmpeg44/bin:$PATH" exec /usr/bin/python3 '
        '-m evaluation.kubric_interpolation._benchmark "$@"',
        "kubric-evaluation",
    ]
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/morphic_frames_to_video/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
