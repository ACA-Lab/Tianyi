"""Generate and score the 100 frozen CREMA-D test clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/latentsync/cremad"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launch,
            "a100-cu124-py310-ffmpeg44-cpu",
            "python",
            "-m",
            "evaluation.cremad_syncnet.prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models/latentsync/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launch,
            "a100-cu124-latentsync",
            "python",
            "-m",
            "evaluation.cremad_syncnet.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
