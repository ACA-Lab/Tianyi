"""Score camera-pose AUC@20 for the FreeSplatter-S CO3D pairs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation.co3d_pose.data import opencv_extrinsic, scenes
from tianyi.models.freesplatter_scene.infer import load_model, predict_poses

VIEW_SLOTS = (0, 4)
SCENE_COUNT = 10


def camera_to_world(annotation):
    transform = np.eye(4)
    transform[:3] = opencv_extrinsic(annotation)
    return np.linalg.inv(transform)


def pose_errors(prediction, annotations):
    first, second = map(camera_to_world, annotations)
    reference = np.linalg.inv(first) @ second
    estimated = np.linalg.inv(prediction[0]) @ prediction[1]

    rotation = cv2.Rodrigues(estimated[:3, :3].T @ reference[:3, :3])[0]
    rotation_error = float(np.linalg.norm(rotation) * 180 / np.pi)
    first_direction, second_direction = estimated[:3, 3], reference[:3, 3]
    denominator = np.linalg.norm(first_direction) * np.linalg.norm(second_direction)
    if denominator == 0 or not np.isfinite(estimated).all():
        raise ValueError("Undefined relative camera direction")
    cosine = first_direction @ second_direction / denominator
    translation_error = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return rotation_error, translation_error


def auc20(errors):
    errors = [0, *sorted(errors)]
    recall = list(np.linspace(0, 1, len(errors)))
    end = int(np.searchsorted(errors, 20))
    return float(np.trapz(recall[:end] + [recall[end - 1]], errors[:end] + [20]) / 20)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["freesplatter_scene"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    pose_dir = output / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    model, config = load_model(device=device)

    rows = []
    for position, (name, paths, annotations) in enumerate(
        scenes(output, limit=SCENE_COUNT)
    ):
        seed = 42 + position
        poses, focals = predict_poses(
            model, config, [paths[i] for i in VIEW_SLOTS], seed
        )
        rotation, translation = pose_errors(poses, [annotations[i] for i in VIEW_SLOTS])
        np.savez_compressed(
            pose_dir / f"{name}.npz", c2w=poses, focals=focals, seed=seed
        )
        rows.append(
            {
                "scene": name,
                "seed": seed,
                "rotation_error_degrees": rotation,
                "translation_direction_error_degrees": translation,
                "max_error_degrees": max(rotation, translation),
            }
        )
        torch.get_device_module(torch.device(device)).empty_cache()

    metrics = {
        "auc20": auc20([row["max_error_degrees"] for row in rows]),
        "pair_count": len(rows),
        "per_pair": rows,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["auc20"])


if __name__ == "__main__":
    main()
