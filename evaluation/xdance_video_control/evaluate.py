"""Generate and score the 15 X-Dance control-video excerpts."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="wan22_fun_a14b_control_q6_k")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model) / "xdance-video-control"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    judge = [ROOT / "scripts/run_a100.sh", "a100-cu117-vbench", "python", "-m"]
    subprocess.run(
        [*judge, "evaluation.xdance_video_control._dataset"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/models" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*judge, "evaluation.xdance_video_control._score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
