"""Align the Human3R trajectory to the tracked TUM poses and score its motion."""

import argparse
import hashlib
import json
import tarfile
from importlib import import_module
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.spatial.transform import Rotation

SEQUENCE = "rgbd_dataset_freiburg3_walking_xyz"
URL = f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/{SEQUENCE}.tgz"


def prepare(directory):
    samples = json.loads(Path(__file__).with_name("frames.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        f"{SEQUENCE}/{row['path']}": directory / Path(row["path"]).name
        for row in samples
    }
    ground_truth_file = directory / "groundtruth.txt"
    files[f"{SEQUENCE}/groundtruth.txt"] = ground_truth_file
    with urlopen(URL) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if member.name in files:
                files.pop(member.name).write_bytes(tar.extractfile(member).read())
                if not files:
                    break
    if files:
        raise FileNotFoundError(", ".join(files))
    frames = [directory / Path(row["path"]).name for row in samples]
    for frame, row in zip(frames, samples):
        if hashlib.sha256(frame.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(
                f"RGB frame differs from the recorded sequence: {frame.name}"
            )
    ground_truth = np.loadtxt(ground_truth_file)
    timestamps = np.array([float(frame.stem) for frame in frames])
    indices = np.abs(timestamps[:, None] - ground_truth[:, 0]).argmin(axis=1)
    matched = ground_truth[indices]
    poses = np.tile(np.eye(4), (len(matched), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(matched[:, 4:8]).as_matrix()
    poses[:, :3, 3] = matched[:, 1:4]
    return frames, poses, matched[:, 0] - timestamps


def score(predicted, truth):
    camera = predicted[:, :3, 3]
    tracked = truth[:, :3, 3]
    source = camera - camera.mean(axis=0)
    target = tracked - tracked.mean(axis=0)
    left, values, right = np.linalg.svd(target.T @ source / len(camera))
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(left @ right))])
    rotation = left @ np.diag(signs) @ right
    scale = np.sum(values * signs) / (np.sum(source**2) / len(camera))
    translation = tracked.mean(axis=0) - scale * rotation @ camera.mean(axis=0)
    aligned = np.tile(np.eye(4), (len(camera), 1, 1))
    aligned[:, :3, 3] = (scale * (rotation @ camera.T)).T + translation
    aligned[:, :3, :3] = rotation @ predicted[:, :3, :3]
    motion = np.linalg.inv(aligned[:-1]) @ aligned[1:]
    tracked_motion = np.linalg.inv(truth[:-1]) @ truth[1:]
    error = np.linalg.inv(tracked_motion) @ motion
    angles = np.degrees(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    return {
        "frames": len(camera),
        "ate_rmse_m": float(
            np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - tracked) ** 2, axis=1)))
        ),
        "rpe_translation_rmse_m": float(
            np.sqrt(np.mean(np.sum(error[:, :3, 3] ** 2, axis=1)))
        ),
        "rpe_rotation_rmse_deg": float(np.sqrt(np.mean(angles**2))),
        "umeyama_scale": float(scale),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["human3r"], required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir
    inference = import_module(f"{model_package}.{args.model}.infer")
    frames, truth, deltas = prepare(output / "frames")
    predicted = inference.predict(frames)
    np.save(output / "predicted.npy", predicted)
    np.save(output / "ground_truth.npy", truth)
    metrics = score(predicted, truth)
    metrics["max_rgb_gt_timestamp_delta_s"] = float(np.abs(deltas).max())
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
