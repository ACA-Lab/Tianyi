"""Score the five single-view meshes with the archived sampled vertex Chamfer-L2 proxy."""

import json
from pathlib import Path

import numpy as np
import trimesh
from sklearn.neighbors import NearestNeighbors


def measure(path, ground_truth, seed):
    mesh = trimesh.load(path, force="mesh")
    pred = np.asarray(mesh.vertices, dtype=np.float32)
    gt = np.asarray(np.load(ground_truth), dtype=np.float32).reshape(-1, 3)
    lo, hi = gt.min(0), gt.max(0)
    center = (lo + hi) / 2
    scale = float(np.max(hi - lo))
    gt, pred = (gt - center) / scale, (pred - center) / scale
    rng = np.random.default_rng(seed)
    gi = rng.choice(len(gt), min(5000, len(gt)), replace=False)
    pi = rng.choice(len(pred), min(5000, len(pred)), replace=False)

    def distance(source, target):
        tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(target)
        return float(np.mean(tree.kneighbors(source, return_distance=True)[0] ** 2))

    a, b = distance(gt[gi], pred), distance(pred[pi], gt)
    return {
        "pred_vertices": len(pred),
        "gt_points": len(gt),
        "gt_to_pred": a,
        "pred_to_gt": b,
        "sampled_symmetric_vertex_chamfer_l2": (a + b) / 2,
        "metric_sample_seed": seed,
    }


def main():
    output = Path("/outputs")
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    rows = []
    for position, fixture in enumerate(fixtures):
        name = fixture["object_id"]
        seed = 42 + position
        record = measure(
            output / "meshes" / f"{name}_seed{seed}.glb",
            output / "references" / (name + ".npy"),
            1000 + position,
        )
        rows.append({"object_id": name, "seed": seed, **record})
    result = {
        "metric": "sampled_symmetric_vertex_chamfer_l2",
        "lower_is_better": True,
        "sample_count": len(rows),
        "mean": float(
            np.mean([r["sampled_symmetric_vertex_chamfer_l2"] for r in rows])
        ),
        "per_object": rows,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
