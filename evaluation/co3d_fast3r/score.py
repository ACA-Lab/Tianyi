"""Score Fast3R with the author's camera pose metric and scene macro average."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from fast3r.eval.cam_pose_metric import calculate_auc, camera_to_rel_deg

from evaluation.co3d_pose.data import opencv_extrinsic, scenes


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["fast3r"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    output = args.output_dir
    cameras = output / "cameras"
    cameras.mkdir(parents=True, exist_ok=True)

    model, config = inference.load_model()
    results = []
    for name, paths, annotations in scenes(output):
        poses = inference.predict_poses(model, config, paths)
        extrinsics = np.broadcast_to(np.eye(4), (len(annotations), 4, 4)).copy()
        extrinsics[:, :3] = np.stack([opencv_extrinsic(ann) for ann in annotations])
        target = np.linalg.inv(extrinsics).astype(np.float32)
        rotation, translation = camera_to_rel_deg(
            torch.from_numpy(poses["camera_to_world"]),
            torch.from_numpy(target),
            torch.device("cpu"),
            len(annotations),
        )
        auc = float(calculate_auc(rotation, translation, max_threshold=30))
        np.savez_compressed(
            cameras / f"{name}.npz",
            **poses,
            rotation_error=rotation.numpy(),
            translation_error=translation.numpy(),
        )
        results.append(
            {
                "scene": name,
                "pairs": len(rotation),
                "pnp_failures": int(poses["pnp_failed"].sum()),
                "auc30": auc,
            }
        )
    summary = {
        "auc30": math.fsum(row["auc30"] for row in results) / len(results),
        "scenes": results,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["auc30"])


if __name__ == "__main__":
    main()
