"""Generate and score the authors' LivePortrait example on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.liveportrait.evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/liveportrait-muxic500"
    )
    args = parser.parse_args()
    prepare(args.output_dir)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/liveportrait/run.sh",
            "--source",
            "/outputs/s9.jpg",
            "--driving",
            "/outputs/d5.pkl",
            "--seed",
            "42",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/liveportrait/deps:/opt/tianyi/insightface:/opt/tianyi/ltx23"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.liveportrait.evaluate",
            "score",
            "--work-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
