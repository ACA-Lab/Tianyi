"""Score the author's relative-pose AUC@20 over all view pairs."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from reloc3r.utils.metric import error_auc, get_rot_err, get_transl_ang_err

from evaluation.co3d_pose.data import opencv_extrinsic, scenes

SCENE_COUNT = 25


def score_pairs(poses, pairs, annotations):
    camera_to_world = []
    for annotation in annotations:
        transform = np.eye(4, dtype=np.float32)
        transform[:3] = opencv_extrinsic(annotation)
        camera_to_world.append(torch.from_numpy(np.linalg.inv(transform)))

    distances = []
    for prediction, (first, second) in zip(poses, pairs):
        # Both poses transform camera two into camera one's coordinates.
        reference = (
            torch.inverse(camera_to_world[first]) @ camera_to_world[second]
        ).numpy()
        predicted_direction = prediction[:3, 3]
        reference_direction = reference[:3, 3]
        distances.append(
            (
                get_rot_err(prediction[:3, :3], reference[:3, :3]),
                get_transl_ang_err(
                    predicted_direction / np.linalg.norm(predicted_direction),
                    reference_direction / np.linalg.norm(reference_direction),
                ),
            )
        )

    errors = np.array(distances)
    if not np.isfinite(errors).all():
        raise ValueError("Relative pose produced a non-finite angular error")
    rotation, translation = errors.T
    return {
        "auc20": float(error_auc(rotation, translation, thresholds=[20])["auc@20"]),
        "rotation_errors": rotation.tolist(),
        "translation_errors": translation.tolist(),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["reloc3r_512"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    output = args.output_dir
    pose_dir = output / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    model, image_size = inference.load_model()
    results = []
    for name, paths, annotations in scenes(output, limit=SCENE_COUNT):
        poses, pairs = inference.predict_pairs(model, image_size, paths)
        np.savez_compressed(
            pose_dir / f"{name}.npz", raw_pose2to1=poses, pair_indices=pairs
        )
        results.append(
            {
                "scene": name,
                "pairs": len(pairs),
                **score_pairs(poses, pairs, annotations),
            }
        )

    metrics = {
        "auc20": float(np.mean([result["auc20"] for result in results])),
        "scene_count": len(results),
        "pair_count": sum(result["pairs"] for result in results),
        "per_scene": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["auc20"])


if __name__ == "__main__":
    main()
