"""Run the Open-H CMR 15-episode future-frame evaluation on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "cosmos_h_surgical_simulator"
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[MODEL])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / MODEL)
    output = parser.parse_args().output_dir.resolve() / "openh-test15-mlu590"
    spec = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [RUN, "--cosmos-h-score", "-m", "evaluation.openh_future_fidelity.prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh",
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
            "--cosmos-h-score",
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
