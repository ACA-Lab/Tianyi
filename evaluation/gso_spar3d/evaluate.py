"""Evaluate Stable Point Aware 3D on the GSO tableware fixture."""

import argparse
import json
from pathlib import Path

import torch

from evaluation.gso_tableware.data import prepare
from evaluation.hy3d_test_object.score import score_mesh
from tianyi.models.stable_point_aware_3d.infer import export_mesh, load_model

# Initial point diffusion state recorded in GSO run full-1798175567444092131.
POINT_NOISE_SEED = 2264076598151319


def transform_reference(source, target, transform):
    with source.open() as vertices, target.open("w") as output:
        for line in vertices:
            if line.startswith("v "):
                position = [*map(float, line.split()[1:]), 1.0]
                values = (
                    sum(coefficient * axis for coefficient, axis in zip(row, position))
                    for row in transform[:3]
                )
                line = "v " + " ".join(f"{value:.9g}" for value in values) + "\n"
            output.write(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/gso_spar3d"))
    output = parser.parse_args().output_dir
    image, reference, transform = prepare(output / "input", with_alpha=True)
    transformed = output / "reference.obj"
    transform_reference(reference, transformed, transform)
    generated = output / "mesh.glb"
    model = load_model()
    torch.cuda.manual_seed(POINT_NOISE_SEED)
    export_mesh(model, image, generated, output / "points.ply")
    metrics = score_mesh(generated, transformed)
    result = {
        "metric": "GSO registered surface Chamfer-L1",
        "value": metrics["chamfer"],
        "point_noise_seed": POINT_NOISE_SEED,
        **metrics,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
