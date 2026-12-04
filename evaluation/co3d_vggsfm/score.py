"""Score the CO3D relative poses for scenes with all eight registered views."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap
from vggsfm.utils.metric import calculate_auc_np

from evaluation.co3d_pose.data import scenes
from tianyi.models.vggsfm.infer import load_runner, reconstruct

VIEW_NAMES = [f"{i:02d}.jpg" for i in range(8)]


def opencv_to_co3d(image):
    extrinsic = np.asarray(image.cam_from_world.matrix())
    pose = np.eye(4)
    pose[:3, :3] = extrinsic[:3, :3].T
    pose[:3, :2] *= -1
    pose[3, :3] = extrinsic[:3, 3]
    pose[3, :2] *= -1
    return pose


def relative_pose(left, right):
    inverse = np.eye(4)
    inverse[:3, :3] = left[:3, :3].T
    inverse[3, :3] = -left[3, :3] @ left[:3, :3].T
    return inverse @ right


def pose_auc(predicted, target):
    rotations, translations = [], []
    for first, second in combinations(range(len(VIEW_NAMES)), 2):
        ref = relative_pose(target[first], target[second])
        pred = relative_pose(predicted[first], predicted[second])
        rotation = ref[:3, :3].T @ pred[:3, :3]
        cos_rotation = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
        rotations.append(np.degrees(np.arccos(cos_rotation)))
        ref_translation, pred_translation = ref[3, :3], pred[3, :3]
        product = np.linalg.norm(ref_translation) * np.linalg.norm(pred_translation)
        cosine = np.dot(ref_translation, pred_translation) / (product + 1e-15)
        translations.append(np.degrees(np.arccos(np.clip(abs(cosine), 0, 1))))
    rotation = np.asarray(rotations)
    translation = np.asarray(translations)
    auc, _ = calculate_auc_np(rotation, translation)
    return {
        "pairs": len(rotation),
        "rotation_mean_deg": float(rotation.mean()),
        "translation_mean_deg": float(translation.mean()),
        "auc30": float(auc),
    }


def score_scene(name, sparse, annotations):
    reconstruction = pycolmap.Reconstruction(str(sparse))
    images = sorted(reconstruction.images.values(), key=lambda image: image.name)
    registered = [image.name for image in images]
    if registered != VIEW_NAMES:
        return {"scene": name, "registered_names": registered, "auc30": None}

    target = np.tile(np.eye(4), (len(VIEW_NAMES), 1, 1))
    for pose, annotation in zip(target, annotations):
        pose[:3, :3] = annotation["viewpoint"]["R"]
        pose[3, :3] = annotation["viewpoint"]["T"]
    return {
        "scene": name,
        "registered_names": registered,
        **pose_auc([opencv_to_co3d(image) for image in images], target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["vggsfm"])
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    pending = sorted(scenes(output))
    inputs = output / "inputs"
    runner = load_runner(inputs / pending[0][0])
    results = []
    for name, views, annotations in pending:
        scene = inputs / name
        images = scene / "images"
        images.mkdir(parents=True, exist_ok=True)
        for entry, image in zip(VIEW_NAMES, views):
            link = images / entry
            if not link.is_symlink():
                link.symlink_to(image.resolve())

        result_dir = output / "reconstructions" / name
        reconstruct(runner, scene, result_dir)
        results.append(score_scene(name, result_dir / "sparse", annotations))

    valid = [row for row in results if row["auc30"] is not None]
    metrics = {
        "scene_count": len(results),
        "valid_scene_count": len(valid),
        "incomplete_scene_count": len(results) - len(valid),
        "pair_count": sum(row["pairs"] for row in valid),
        "auc30_equal_scene_mean": float(np.mean([row["auc30"] for row in valid]))
        if valid
        else None,
        "scenes": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["auc30_equal_scene_mean"])


if __name__ == "__main__":
    main()
