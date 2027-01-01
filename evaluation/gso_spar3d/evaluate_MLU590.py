"""Evaluate Stable Point Aware 3D on GSO object 115."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(output):
    import torch
    import torch_mlu  # noqa: F401

    from evaluation.gso_spar3d.evaluate import POINT_NOISE_SEED, transform_reference
    from evaluation.gso_tableware.data import prepare
    from evaluation.hy3d_test_object.score import score_mesh
    from tianyi.platforms.MLU_590.stable_point_aware_3d.infer import (
        export_mesh,
        load_model,
    )

    image, reference, transform = prepare(output / "input", with_alpha=True)
    transformed = output / "reference.obj"
    transform_reference(reference, transformed, transform)
    generated = output / "mesh.glb"
    # PointNoise reads the device seed during model construction.
    torch.mlu.manual_seed(POINT_NOISE_SEED)
    export_mesh(load_model(), image, generated, output / "points.ply")
    metrics = score_mesh(generated, transformed)
    result = {
        "metric": "GSO registered surface Chamfer-L1",
        "value": metrics["chamfer"],
        "point_noise_seed": POINT_NOISE_SEED,
        **metrics,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["metric"], result["value"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["stable_point_aware_3d"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gso_spar3d"))
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--spar3d",
            "-m",
            "evaluation.gso_spar3d.evaluate_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    if os.environ.get("TIANYI_SPAR3D_RUNTIME") == "1":
        evaluate(Path("/outputs"))
    else:
        main()
