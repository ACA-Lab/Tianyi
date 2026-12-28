"""Evaluate TRELLIS.2 GGUF Q4 on the registered GSO tableware fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_tableware.score import normalize, sampled_surface


def score(mesh, reference, transform):
    predicted, _ = normalize(sampled_surface(mesh))
    target, _ = normalize(sampled_surface(reference))
    target = target @ transform[:3, :3].T + transform[:3, 3]
    matrix, aligned, cost = trimesh.registration.icp(
        predicted,
        target,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = cKDTree(target).query(aligned)[0].mean()
    backward = cKDTree(aligned).query(target)[0].mean()
    return {
        "value": float((forward + backward) / 2),
        "icp_cost": float(cost),
        "icp_matrix": matrix.tolist(),
    }


def main(reconstruct=None):
    from evaluation.gso_registered_data import prepare_registered_rgb

    if reconstruct is None:
        from tianyi.models.trellis2_gguf_q4.infer import reconstruct

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/trellis2_gguf_q4/gso1")
    )
    args = parser.parse_args()
    for _, fixture, directory in prepare_registered_rgb(args.output_dir, count=1):
        mesh = directory / "generated_q4.glb"
        reconstruct(directory / "input.png", mesh, seed=42)
        metrics = {
            "metric": "GSO1 bbox-normalized ICP-aligned symmetric surface Chamfer-L1",
            "object_key": fixture["object_key"],
            **score(
                mesh, directory / "reference.obj", np.asarray(fixture["gt_transform"])
            ),
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
        )
        print(json.dumps(metrics))


if __name__ == "__main__":
    main()
