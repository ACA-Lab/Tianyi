"""Generate and score 15 HyperMotion clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/hypermotion/xdance-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    launcher = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run(
            [*launcher, "evaluation.hypermotion_xdance.evaluate", "--prepare-only"],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/hypermotion/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [*launcher, "evaluation.hypermotion_xdance._score_MUXIC500"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
