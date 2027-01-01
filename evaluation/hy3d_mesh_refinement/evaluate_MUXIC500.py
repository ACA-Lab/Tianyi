"""Evaluate UltraShape on the shared HY3D-Bench coarse mesh on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ultrashape",))
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    coarse = args.coarse.resolve()
    if not coarse.is_file():
        parser.error(f"Missing coarse mesh from the A100 evaluation: {coarse}")
    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "hy3d_mesh_refinement_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASSET_DIR": str(coarse.parent),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/ultrashape:/opt/tianyi/ultrashape/deps:/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/triposg/deps:/opt/tianyi/diffree/deps",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-c",
            "from evaluation.hy3d_mesh_refinement.score import main; "
            "main(reuse_coarse=True)",
            "--model",
            args.model,
            "--coarse",
            f"/assets/{coarse.name}",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
