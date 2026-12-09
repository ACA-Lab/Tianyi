"""Score relative camera pose over all 28 view pairs in each CO3D scene."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from vggt.utils.geometry import closed_form_inverse_se3
from vggt.utils.rotation import mat_to_quat

from evaluation.co3d_pose.data import opencv_extrinsic, scenes


def relative_poses(cameras, first, second):
    poses = torch.from_numpy(cameras)
    last = poses.new_tensor([0, 0, 0, 1]).expand(len(poses), 1, 4)
    poses = torch.cat([poses, last], dim=1)
    return poses[first].bmm(closed_form_inverse_se3(poses[second]))


def pose_errors(predicted, target, reverse_pairs=False):
    first, second = torch.combinations(torch.arange(len(target)), 2).unbind(-1)
    if reverse_pairs:
        first, second = second, first
    pred = relative_poses(predicted, first, second)
    ref = relative_poses(target, first, second)
    q_dot = (mat_to_quat(pred[:, :3, :3]) * mat_to_quat(ref[:, :3, :3])).sum(1)
    rotation = torch.acos(1 - 2 * (1 - q_dot.square()).clamp_min(1e-15)).rad2deg()

    t_pred, t_ref = pred[:, :3, 3], ref[:, :3, 3]
    t_pred = t_pred / (t_pred.norm(dim=1, keepdim=True) + 1e-15)
    t_ref = t_ref / (t_ref.norm(dim=1, keepdim=True) + 1e-15)
    loss = (1 - (t_pred * t_ref).sum(1).square()).clamp_min(1e-15)
    angle = torch.acos((1 - loss).sqrt())
    angle = torch.nan_to_num(angle, nan=1e6, posinf=1e6, neginf=1e6).rad2deg()
    translation = torch.minimum(angle, (180 - angle).abs())
    return rotation.numpy(), translation.numpy()


def auc30(rotation, translation):
    counts, _ = np.histogram(np.maximum(rotation, translation), bins=np.arange(31))
    return float(np.cumsum(counts / len(rotation)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["vggt_1b"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--generate-only", action="store_true")
    phase.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    poses = output / "cameras"
    poses.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        from tianyi.models.vggt_1b.infer import cameras, load_model

        model = load_model()
    results = []
    for name, paths, annotations in scenes(
        output, materialize_images=not args.score_only
    ):
        prediction = poses / f"{name}.npz"
        if args.score_only:
            with np.load(prediction, allow_pickle=False) as stored:
                extrinsic, intrinsic = stored["extrinsic"], stored["intrinsic"]
        else:
            extrinsic, intrinsic = cameras(model, paths)
        if args.generate_only:
            np.savez_compressed(prediction, extrinsic=extrinsic, intrinsic=intrinsic)
            continue
        target = np.stack([opencv_extrinsic(ann) for ann in annotations])
        rotation, translation = pose_errors(extrinsic[0], target)
        if not args.score_only:
            np.savez_compressed(
                prediction,
                extrinsic=extrinsic,
                intrinsic=intrinsic,
                rotation_error=rotation,
                translation_error=translation,
            )
        results.append(
            {
                "scene": name,
                "pairs": len(rotation),
                "auc30": auc30(rotation, translation),
            }
        )
    if args.generate_only:
        return
    summary = {
        "auc30": math.fsum(row["auc30"] for row in results) / len(results),
        "scenes": results,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["auc30"])


if __name__ == "__main__":
    main()
