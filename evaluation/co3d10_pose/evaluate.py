"""Prepare the frozen CO3D-10 scenes and score relative camera pose."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluation.co3d_pose.data import scenes
from evaluation.co3d_pose.score import auc30, opencv_extrinsic, pose_errors

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(work_dir, fixtures):
    requests = []
    for name, images, annotations in scenes(work_dir, limit=len(fixtures)):
        hashes = [hashlib.sha256(image.read_bytes()).hexdigest() for image in images]
        if hashes != fixtures[name]:
            raise ValueError(f"CO3D source images changed for {name}.")
        folder = images[0].parent
        (folder / "cameras.json").write_text(json.dumps(annotations) + "\n")
        requests.append(
            {
                "images": [str(image) for image in images],
                "output": str(work_dir / "predictions" / name / "reconstruction.npz"),
            }
        )
    (work_dir / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def score_scene(camera_poses, annotations):
    target = np.stack([opencv_extrinsic(ann) for ann in annotations]).astype(np.float32)
    # The model returns camera-to-world poses. The metric evaluates world-to-camera.
    rotation = camera_poses[:, :3, :3].transpose(0, 2, 1)
    translation = -(rotation @ camera_poses[:, :3, 3:])
    predicted = np.concatenate((rotation, translation), axis=2)
    return 100 * auc30(*pose_errors(predicted, target, reverse_pairs=True))


def score(work_dir, fixtures):
    scores = {}
    for name in fixtures:
        path = work_dir / "predictions" / name / "reconstruction.npz"
        with np.load(path) as result:
            camera_poses = result["camera_poses"][0]
        if camera_poses.shape != (8, 4, 4) or not np.isfinite(camera_poses).all():
            raise ValueError(f"Invalid camera poses for {name}.")
        annotations = json.loads(
            (work_dir / "images" / name / "cameras.json").read_text()
        )
        scores[name] = score_scene(camera_poses, annotations)
    return {"auc30_percent": mean(scores.values()), "scenes": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = json.loads(FIXTURES.read_text())
    if args.command == "prepare":
        prepare(args.work_dir, fixtures)
    else:
        result = score(args.work_dir, fixtures)
        (args.work_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["auc30_percent"])


if __name__ == "__main__":
    main()
