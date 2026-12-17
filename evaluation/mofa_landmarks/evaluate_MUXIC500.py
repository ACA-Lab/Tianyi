"""Evaluate MOFA Hybrid on 15 driver clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_muxic500.sh"
MOFA = "/opt/tianyi/mofa-hybrid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("mofa_video_hybrid",), default="mofa_video_hybrid"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": f"{MOFA}:{MOFA}/sadtalker_video2pose:{MOFA}/deps",
    }
    if not args.score_only:
        subprocess.run(
            [
                RUN,
                "--cpu",
                "--bash",
                "-c",
                "export PATH=/opt/tianyi/ffmpeg44/bin:$PATH\n"
                "exec python3 -B -m evaluation.mofa_landmarks.evaluate --prepare /outputs",
            ],
            env=env,
            check=True,
        )
        run = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [run, "--requests", "/outputs/requests.json"], env=env, check=True
        )
    subprocess.run(
        [
            RUN,
            "-m",
            "evaluation.mofa_landmarks.score",
            "--inputs",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
