"""Evaluate a predicted surface mesh against the scanned TABLEWARE_SET mesh."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def sampled_surface(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, 20000, seed=42)
    return np.asarray(points, dtype=np.float64)


def normalize(points):
    low, high = points.min(axis=0), points.max(axis=0)
    diagonal = float(np.linalg.norm(high - low))
    return (points - (low + high) / 2) / diagonal, diagonal


def chamfer(predicted_mesh, reference_mesh, gt_transform):
    predicted, pred_diagonal = normalize(sampled_surface(predicted_mesh))
    reference = sampled_surface(reference_mesh)
    aligned_reference = (
        np.c_[reference, np.ones(len(reference))] @ np.asarray(gt_transform).T
    )
    reference, gt_diagonal = normalize(aligned_reference[:, :3])
    transform, registered, _ = trimesh.registration.icp(
        predicted, reference, scale=False, reflection=False, translation=True
    )
    forward = cKDTree(reference).query(registered)[0].mean()
    backward = cKDTree(registered).query(reference)[0].mean()
    return {
        "chamfer": float((forward + backward) / 2),
        "predicted_bbox_diagonal": pred_diagonal,
        "transformed_gt_bbox_diagonal": gt_diagonal,
        "icp_transform": transform.tolist(),
    }


def main(platform="models"):
    from evaluation.gso_tableware.data import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--platform", choices=("A100", "MUXI_C500"), default="A100")
    args = parser.parse_args()
    if args.platform == "MUXI_C500":
        platform = "platforms.MUXI_C500"
    image, reference, transform = prepare(
        args.output_dir / "inputs",
        with_alpha=platform != "platforms.MLU_590"
        and (
            args.model.startswith("openlrm_")
            or args.model in ("hunyuan3d_2_shape", "hunyuan3d_21_shape")
        ),
    )
    inference = import_module(f"tianyi.{platform}.{args.model}.infer")
    config_path = (
        Path(__file__).resolve().parents[2]
        / "tianyi"
        / "models"
        / args.model
        / "config.json"
    )
    config = json.loads(config_path.read_text())
    predicted = args.output_dir / ("tableware." + config.get("mesh_format", "ply"))
    inference.load_model().export(image, predicted)
    metrics = chamfer(predicted, reference, transform)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
