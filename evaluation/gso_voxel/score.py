"""Score 3DVQVAE reconstructions on the five fixed GSO meshes."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree


def score(path):
    with np.load(path) as result:
        original = result["original"]
        reconstructed = result["reconstructed"]
    intersection = np.count_nonzero(original & reconstructed)
    union = np.count_nonzero(original | reconstructed)
    resolution = original.shape[0]
    reference_points = np.argwhere(original) / resolution
    reconstruction_points = np.argwhere(reconstructed) / resolution
    forward = cKDTree(reconstruction_points).query(reference_points, workers=4)[0]
    backward = cKDTree(reference_points).query(reconstruction_points, workers=4)[0]
    return {
        "iou": intersection / union,
        "voxel_center_chamfer_l1": float((forward.mean() + backward.mean()) / 2),
    }


def main():
    output = Path("/outputs")
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    samples = [
        {"object_key": row["object_key"], **score(Path(row["output"]))}
        for row in requests
    ]
    metrics = {
        "mean_iou": mean(row["iou"] for row in samples),
        "mean_voxel_center_chamfer_l1": mean(
            row["voxel_center_chamfer_l1"] for row in samples
        ),
        "samples": samples,
    }
    text = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
