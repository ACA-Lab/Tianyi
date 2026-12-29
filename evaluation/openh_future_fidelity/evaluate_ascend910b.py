"""Score the 12 future frames of each Open-H CMR test episode on Ascend 910B."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.openh_future_fidelity.evaluate import FIXTURES, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/cosmos_h_surgical/openh_test15_ascend910b",
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    spec = json.loads(FIXTURES.read_text())
    runner = ROOT / "scripts/run_ascend910b.sh"
    model = ROOT / "tianyi/platforms/Ascend_910B/cosmos_h_surgical_simulator/run.sh"

    subprocess.run(
        [runner, "-m", "evaluation.openh_future_fidelity.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            model,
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
            runner,
            "--bash",
            "-c",
            "PATH=/opt/ffmpeg44/bin:$PATH exec python -m evaluation.openh_future_fidelity.score "
            "--comparisons /outputs/cmr_versius/comparison --output /outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
