"""Evaluate the archived TripoSR-iOS route on the GSO tableware fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_tableware.data import prepare
from evaluation.gso_tableware.score import normalize, sampled_surface
from tianyi.models.triposr_ios.infer import export_mesh, load_model


def score(predicted, reference, transform):
    generated, _ = normalize(sampled_surface(predicted))
    target, _ = normalize(sampled_surface(reference))
    target = target @ transform[:3, :3].T + transform[:3, 3]
    matrix, aligned, cost = trimesh.registration.icp(
        generated,
        target,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = cKDTree(target).query(aligned)[0].mean()
    backward = cKDTree(aligned).query(target)[0].mean()
    return {
        "metric": "GSO1 Chamfer-L1",
        "value": float((forward + backward) / 2),
        "icp_cost": float(cost),
        "icp_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_triposr_ios")
    )
    parser.add_argument(
        "--platform", choices=("a100", "muxic500", "ascend910b"), default="a100"
    )
    args = parser.parse_args()
    device = "cuda"
    load = load_model
    if args.platform == "muxic500":
        from tianyi.platforms.MUXI_C500.triposr_ios.infer import load_model as load

    elif args.platform == "ascend910b":
        from tianyi.platforms.Ascend_910B.triposr_ios.infer import load_model as load

        device = "npu"

    output = args.output_dir
    image, reference, transform = prepare(output / "input")
    predicted = output / "mesh.ply"
    export_mesh(load(), image, predicted, device=device)
    metrics = score(predicted, reference, np.asarray(transform))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
