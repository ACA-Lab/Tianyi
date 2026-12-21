"""Evaluate tableware mesh reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPENLRM_PATH = "/opt/tianyi/openlrm:/opt/tianyi/openlrm/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/lucidfusion/deps"
SHAPE_DEPS = "/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/lucidfusion/deps"
SHAPE_PATHS = {
    "hunyuan3d_2_shape": f"/opt/tianyi/hunyuan3d2:{SHAPE_DEPS}",
    "hunyuan3d_21_shape": f"/opt/tianyi/hunyuan3d21/deps:/opt/tianyi/hunyuan3d21/hy3dshape:{SHAPE_DEPS}",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "hunyuan3d_2_shape",
            "hunyuan3d_21_shape",
            "openlrm_obj_small",
            "openlrm_obj_base",
            "openlrm_obj_large",
            "openlrm_mix_large",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "gso_tableware_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": SHAPE_PATHS.get(args.model, OPENLRM_PATH),
    }
    if args.model in SHAPE_PATHS:
        env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_tableware.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--platform",
            "MUXI_C500",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
