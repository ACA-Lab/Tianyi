"""Run and score the Lumen author example on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.lumen_relighting.evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/lumen/author-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/lumen/run.sh",
                "--video",
                "/outputs/source.mp4",
                "--mask",
                "/outputs/mask.mp4",
                "--prompt",
                "一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上",
                "--seed",
                "42",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.lumen_relighting.evaluate",
            "score",
            "--work-dir",
            "/outputs",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
