"""Generate the 15 X-Dance clips on C500 and score them with VBench I2V."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.scail2_sat_xdance.evaluate import ROOT

MODEL = ROOT / "tianyi/platforms/MUXI_C500/scail2_sat"
RUN = ROOT / "scripts/run_muxic500.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/scail2_sat/xdance-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = str(args.output_dir.resolve())
    devices = os.environ["MUXI_RENDER_DEVICES"]
    first = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": output,
        "MUXI_RENDER_DEVICES": devices.split(",")[0],
    }
    if not args.score_only:
        subprocess.run(
            [RUN, "-m", "evaluation.scail2_sat_xdance.prepare"],
            env={
                **first,
                "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/scail2-sat/deps",
            },
            check=True,
        )
        subprocess.run(
            [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"],
            env={**first, "MUXI_RENDER_DEVICES": devices},
            check=True,
        )
    subprocess.run(
        [
            RUN,
            "-m",
            "evaluation.vbench_i2v._score_MUXIC500",
            "--fixtures",
            "/workspace/evaluation/scail2_sat_xdance/fixtures.json",
            "--expected-frames",
            "33",
            "--metric-name",
            "vbench_i2v_xdance_task_matched_proxy_macro_mean_10",
        ],
        env={
            **first,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
