"""Reconstruct the coarse HY3D-Bench mesh, refine it, and score both surfaces."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evaluation.hy3d_test_object.data import prepare
from evaluation.hy3d_test_object.score import score_mesh
from tianyi.models.ultrashape.infer import refine


def main(*, reuse_coarse=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ultrashape"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    images, reference = prepare({"front": "000.png"}, output / "inputs")
    coarse = args.coarse or output / "coarse.glb"
    refined = output / "refined.glb"
    if not reuse_coarse:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.models.hy3d_bench_2048.infer",
                "--image",
                str(images["front"]),
                "--output",
                str(coarse),
            ],
            check=True,
        )
    refine(images["front"], coarse, refined)
    coarse_cd = score_mesh(coarse, reference)["chamfer"]
    refined_cd = score_mesh(refined, reference)["chamfer"]
    metrics = {
        "coarse_cd": coarse_cd,
        "refined_cd": refined_cd,
        "improvement": coarse_cd - refined_cd,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
