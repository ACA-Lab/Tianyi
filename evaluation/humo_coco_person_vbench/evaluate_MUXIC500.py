"""Evaluate HuMo on the 15 fixed COCO person and caption pairs."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.humo_coco_person_vbench.evaluate import FIXTURES, ROOT, prepare

MODEL = "wan21_humo_17b_q4_k_s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL], default=MODEL)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/wan21_humo_17b_q4_k_s/muxic500/coco-person15"),
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.vbench_i2v._score_MUXIC500",
            "--fixtures",
            str(FIXTURES.relative_to(ROOT)),
            "--expected-frames",
            "33",
            "--device",
            "cpu",
            "--exclude-camera-motion",
            "--metric-name",
            "vbench_i2v_macro_mean_9_humo_coco_person15_proxy_excluding_camera_motion",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
