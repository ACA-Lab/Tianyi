"""Compare Ref2Font V3 atlases with the three reference fonts on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ref2font_v3/atlas-ascend910b",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu_env = {**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/comfy-qwen"}
    evaluate = [
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.ref2font_atlas.evaluate",
    ]
    if not args.score_only:
        subprocess.run(
            [*evaluate, "prepare", "--work-dir", "/outputs"], check=True, env=cpu_env
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/ref2font_v3/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [*evaluate, "score", "--work-dir", "/outputs"], check=True, env=cpu_env
    )


if __name__ == "__main__":
    main()
