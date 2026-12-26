"""Run Live-Avatar and score seven StreamEval clips with SyncNet on C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.live_avatar_syncnet.evaluate import OUTPUT, prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        host_output = (
            Path(os.environ.get("TIANYI_OUTPUT_DIR", ROOT / "outputs")) / OUTPUT.name
        )
        host_output.mkdir(parents=True, exist_ok=True)
        prepare(host_output)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/live_avatar/run.sh",
                "--requests",
                OUTPUT / "requests.json",
                "--output-dir",
                OUTPUT,
            ],
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.live_avatar_syncnet.evaluate",
            "--score-only",
        ],
        env={**os.environ, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/mochabench-syncnet"},
        check=True,
    )


if __name__ == "__main__":
    main()
