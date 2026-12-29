"""Evaluate tableware mesh reconstruction on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "hunyuan3d_2_shape",
            "openlrm_obj_small",
            "openlrm_mix_large",
            "openlrm_obj_large",
            "openlrm_obj_base",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "gso_tableware_ascend910b"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": (
            "/opt/tianyi/hunyuan3d2:/opt/sd1"
            if args.model == "hunyuan3d_2_shape"
            else "/opt/OpenLRM"
        ),
    }
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.gso_tableware.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--platform",
            "Ascend_910B",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
