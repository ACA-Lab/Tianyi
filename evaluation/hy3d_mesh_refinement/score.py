"""Reconstruct the coarse HY3D-Bench mesh, refine it, and score both surfaces."""

import argparse
import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from evaluation.hy3d_test_object.data import prepare
from evaluation.hy3d_test_object.score import score_mesh


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ultrashape"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse", type=Path)
    args = parser.parse_args()
    model = import_module(f"{model_package}.ultrashape.infer")
    output = args.output_dir
    images, reference = prepare({"front": "000.png"}, output / "inputs")
    coarse = args.coarse or output / "coarse.glb"
    refined = output / "refined.glb"
    if args.coarse is None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                model.COARSE_MODULE,
                "--image",
                str(images["front"]),
                "--output",
                str(coarse),
            ],
            check=True,
        )
    model.refine(images["front"], coarse, refined)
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
