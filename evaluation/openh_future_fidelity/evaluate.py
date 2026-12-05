"""Run the Open-H CMR 15-episode future-frame evaluation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")
RUN = ROOT / "scripts/run_a100.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/cosmos_h_surgical/openh_test15",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(FIXTURES.read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            RUN,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.openh_future_fidelity.prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models/cosmos_h_surgical_simulator/run.sh",
            "--dataset",
            f"/outputs/dataset/{spec['procedure']}",
            "--episodes",
            ",".join(map(str, spec["episode_ids"])),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            RUN,
            "a100-cu124-py310-ffmpeg44-cpu",
            "python",
            "-m",
            "evaluation.openh_future_fidelity.score",
            "--comparisons",
            "/outputs/cmr_versius/comparison",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
