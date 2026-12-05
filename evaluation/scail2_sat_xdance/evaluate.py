"""Generate the X-Dance proxy and score the ten VBench-I2V dimensions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/scail2_sat"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/scail2_sat/xdance"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    devices = os.environ.get("GPU_ID", "0,1")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output), "GPU_ID": devices}
    first_device = {**env, "GPU_ID": devices.split(",")[0]}
    run = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            run,
            "a100-cu124-scail2-sat",
            "python",
            "-m",
            "evaluation.scail2_sat_xdance.prepare",
        ],
        env=first_device,
        check=True,
    )
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            run,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_i2v._score",
            "--fixtures",
            "/workspace/evaluation/scail2_sat_xdance/fixtures.json",
            "--expected-frames",
            "33",
            "--metric-name",
            "vbench_i2v_xdance_task_matched_proxy_macro_mean_10",
        ],
        env=first_device,
        check=True,
    )


if __name__ == "__main__":
    main()
