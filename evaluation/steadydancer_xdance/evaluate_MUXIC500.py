"""Generate and score the 15 frozen X-Dance pairs on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.steadydancer_xdance.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/steadydancer_xdance")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--cpu",
                "-m",
                "evaluation.steadydancer_xdance.protocol",
                "prepare",
            ],
            env=env,
            check=True,
        )
        launcher = ROOT / "tianyi/platforms/MUXI_C500/steadydancer_gguf/run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    subprocess.run(
        [runner, "-m", "evaluation.steadydancer_xdance._score_MUXIC500"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
