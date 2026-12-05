"""Download the fixed CO3D views and write their world-to-camera annotations."""

from pathlib import Path

import numpy as np

from evaluation.co3d_pose.data import opencv_extrinsic, scenes


def main():
    output = Path("/outputs")
    ground_truth = output / "ground_truth"
    ground_truth.mkdir(parents=True, exist_ok=True)
    for name, _, annotations in scenes(output):
        poses = np.stack([opencv_extrinsic(annotation) for annotation in annotations])
        np.savez_compressed(ground_truth / f"{name}.npz", extrinsics_w2c=poses)


if __name__ == "__main__":
    main()
