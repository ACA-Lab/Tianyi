"""Evaluate HuMo on the 15 COCO person and caption pairs used on A100."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.humo_coco_person_vbench.evaluate import FIXTURES, prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["wan21_humo_17b_q4_k_s"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "coco-person15-mlu590"
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench",
            "-m",
            "evaluation.vbench_i2v._score_MLU590",
            "--fixtures",
            str(FIXTURES.relative_to(ROOT)),
            "--expected-frames",
            "33",
            "--exclude-camera-motion",
            "--metric-name",
            "vbench_i2v_macro_mean_9_humo_coco_person15_proxy_excluding_camera_motion",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
