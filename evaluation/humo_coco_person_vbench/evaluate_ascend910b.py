"""Score HuMo on COCO Person15 with the nine VBench I2V dimensions."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.humo_coco_person_vbench.evaluate import FIXTURES, MODEL, ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "coco-person15-ascend910b",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / MODEL.name / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.vbench_i2v._score_ascend910b",
            "--device",
            "cpu",
            "--fixtures",
            str(FIXTURES.relative_to(ROOT)),
            "--expected-frames",
            "33",
            "--exclude-camera-motion",
            "--metric-name",
            "vbench_i2v_macro_mean_9_humo_coco_person15_proxy_excluding_camera_motion",
        ],
        env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/vbench:/opt/pixart"},
        check=True,
    )


if __name__ == "__main__":
    main()
