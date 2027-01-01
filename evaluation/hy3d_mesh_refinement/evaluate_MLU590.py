"""Refine the A100 coarse mesh with UltraShape on MLU590."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ultrashape"])
    parser.add_argument("--coarse", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = ROOT / "outputs" / args.model
    coarse = args.coarse or root / "hy3d_mesh_refinement/coarse.glb"
    if not coarse.is_file():
        parser.error(
            f"Pass the coarse.glb from the A100 evaluation with --coarse. Missing {coarse}"
        )
    output = (args.output_dir or root / "hy3d-mesh-refinement-mlu590").resolve()
    output.mkdir(parents=True, exist_ok=True)
    if coarse.resolve() != output / "coarse.glb":
        shutil.copyfile(coarse, output / "coarse.glb")
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ultrashape",
            "-c",
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.hy3d_mesh_refinement.score import main; "
            "set_precision(); main()",
            "--coarse",
            "/outputs/coarse.glb",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
