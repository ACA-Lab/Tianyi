"""Score AnySplat's relative camera pose with the author's CO3D metric."""

import json
from pathlib import Path

import numpy as np
import torch
from src.utils.pose import (
    align_to_first_camera,
    calculate_auc_np,
    convert_pt3d_RT_to_opencv,
    se3_to_relative_pose_error,
)


def score_scene(prediction, annotations):
    cameras = [entry["viewpoint"] for entry in annotations]
    reference = np.stack([convert_pt3d_RT_to_opencv(c["R"], c["T"]) for c in cameras])
    bottom = torch.tensor([0, 0, 0, 1], dtype=torch.float32).expand(4, 1, 4)
    target = align_to_first_camera(
        torch.cat((torch.from_numpy(reference).float(), bottom), dim=1)
    )
    predicted = torch.cat((torch.from_numpy(prediction).float(), bottom), dim=1)
    rotation, translation = se3_to_relative_pose_error(predicted, target, 4)
    rotation, translation = rotation.numpy(), translation.numpy()
    auc, _ = calculate_auc_np(rotation, translation, max_threshold=30)
    return {
        "auc30": float(auc),
        "rotation_errors": rotation.tolist(),
        "translation_errors": translation.tolist(),
    }


def main():
    root = Path("/outputs")
    selection = Path(__file__).parents[1] / "co3d_pose/scenes.json"
    scenes = list(json.loads(selection.read_text()))[:10]
    metrics = {}
    for name in scenes:
        annotations = json.loads((root / "images" / name / "cameras.json").read_text())
        with np.load(root / "predictions" / f"{name}.npz") as file:
            metric = score_scene(file["extrinsic_w2c"][0], annotations)
        metrics[name] = metric
    report = {
        "auc30": float(np.mean([row["auc30"] for row in metrics.values()])),
        "scenes": metrics,
        "pairs": 60,
    }
    (root / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["auc30"])


if __name__ == "__main__":
    main()
