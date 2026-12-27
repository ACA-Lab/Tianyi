"""Evaluate ControlNet Union ProMax on the MultiGen depth subset using Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.multigen_depth.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/controlnet_union_promax_ascend910b"),
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/flux:/opt/sd1:/opt/wan",
    }
    runner = ROOT / "scripts/run_ascend910b.sh"
    subprocess.run(
        ["bash", runner, "-m", "evaluation.multigen_depth._dataset"],
        env=env,
        check=True,
    )
    # One process keeps the same random stream across all 50 batches.
    launcher = ROOT / "tianyi/platforms/Ascend_910B/controlnet_union_promax/run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        ["bash", runner, "-m", "evaluation.multigen_depth._score_ascend910b"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
