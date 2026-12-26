"""Score reconstruction of a single watertight object from HY3D-Bench."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_tableware.score import normalize, sampled_surface
from evaluation.hy3d_test_object.data import prepare


def score_mesh(generated, reference):
    prediction, _ = normalize(sampled_surface(generated))
    target, _ = normalize(sampled_surface(reference))
    transform, aligned, cost = trimesh.registration.icp(
        prediction,
        target,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = float(cKDTree(target).query(aligned)[0].mean())
    backward = float(cKDTree(aligned).query(target)[0].mean())
    return {
        "chamfer": (forward + backward) / 2,
        "pred_to_gt": forward,
        "gt_to_pred": backward,
        "icp_cost": float(cost),
        "icp_transform": transform.tolist(),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--platform", choices=("A100", "MUXI_C500"), default="A100")
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    config = (
        Path(__file__).resolve().parents[2]
        / "tianyi/models"
        / args.model
        / "config.json"
    )
    config = json.loads(config.read_text())
    images, reference = prepare(config["views"], args.output_dir / "inputs")
    predicted = args.output_dir / config.get("mesh_filename", "generated.glb")
    if args.platform == "MUXI_C500":
        inference = import_module(f"tianyi.platforms.MUXI_C500.{args.model}.infer")
    inference.reconstruct(images, predicted)
    metrics = score_mesh(predicted, reference)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
