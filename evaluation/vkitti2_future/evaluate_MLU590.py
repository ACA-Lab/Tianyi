"""Evaluate Vista on the 15 Virtual KITTI 2 driving sequences."""

import argparse
import os
import subprocess

from evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("vista",))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = ROOT / "outputs" / args.model / "vkitti2-mlu590"
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/vista/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--cpu-image-metrics",
            "-m",
            "evaluation.vkitti2_future.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
