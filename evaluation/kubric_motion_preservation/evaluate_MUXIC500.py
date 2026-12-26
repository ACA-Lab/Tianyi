"""Evaluate C500 video motion preservation on 15 frozen Kubric clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kubric_motion_preservation_muxic500"),
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    score_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/ati:/opt/tianyi/transformers-5.8",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.kubric_motion_preservation._benchmark",
    ]
    subprocess.run([*cpu, "prepare", "/outputs"], env=score_env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/ltx23_3dreal/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score", "/outputs"], env=score_env, check=True)


if __name__ == "__main__":
    main()
