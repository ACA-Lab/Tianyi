"""Evaluate One-to-All 1.3B on the 15 DAVIS clips."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.one_to_all_davis.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_13b_ascend910b")
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": (
            "/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:/opt/tianyi/wam"
        ),
    }
    runner = ROOT / "scripts/run_ascend910b.sh"
    model = ROOT / "tianyi/platforms/Ascend_910B/one_to_all_13b/run.sh"

    def run_cpu(module):
        command = f"TORCH_DEVICE_BACKEND_AUTOLOAD=0 exec python -m evaluation.one_to_all_davis.{module}"
        subprocess.run([runner, "--bash", "-c", command], env=env, check=True)

    run_cpu("_prepare")
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    run_cpu("_score")


if __name__ == "__main__":
    main()
