"""Measure symmetric Chamfer-L1 for the five reconstructed Dora meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from evaluation.dora_triposf.data import prepare
from evaluation.gso_tableware.score import sampled_surface
from tianyi.models.triposf.infer import load_model, reconstruct


def chamfer(reconstruction, reference):
    predicted, target = sampled_surface(reconstruction), sampled_surface(reference)
    forward = float(cKDTree(target).query(predicted)[0].mean())
    backward = float(cKDTree(predicted).query(target)[0].mean())
    return {
        "chamfer_l1": (forward + backward) / 2,
        "reconstruction_to_gt": forward,
        "gt_to_reconstruction": backward,
    }


def main(model_loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["triposf"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    fixtures = list(prepare(args.output_dir))
    model = model_loader()
    results = []
    for fixture, mesh in fixtures:
        seed = 42 + fixture["position"]
        normalized = mesh.with_name("input_normalized.obj")
        output = mesh.with_name("reconstruction.obj")
        reconstruct(model, mesh, output, normalized, seed)
        results.append(
            {
                "position": fixture["position"],
                "seed": seed,
                **chamfer(output, normalized),
            }
        )
    metrics = {
        "metric": "Dora Level 1 symmetric Chamfer-L1",
        "value": float(np.mean([row["chamfer_l1"] for row in results])),
        "objects": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
