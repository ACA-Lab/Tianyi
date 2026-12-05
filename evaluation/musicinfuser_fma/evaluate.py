"""Generate and score the frozen 15-track FMA Small evaluation subset."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import requests

from evaluation.zip_members import download_member

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/musicinfuser"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    spec = json.loads(FIXTURES.read_text())
    with requests.Session() as session:
        for row in spec["fixtures"]:
            download_member(session, spec["url"], row["audio"], row["member"], output)

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "tianyi/models/musicinfuser/run.sh"
    for row in spec["fixtures"]:
        subprocess.run(
            [
                launch,
                "--audio",
                f"/outputs/{row['audio']}",
                "--prompt",
                row["prompt"],
                "--seed",
                str(row["seed"]),
                "--output",
                f"/outputs/videos/{row['id']}.mp4",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.musicinfuser_fma.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
