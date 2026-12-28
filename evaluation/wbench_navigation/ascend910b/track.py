"""Estimate camera poses with MegaSAM's monocular DROID tracker."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

MEGASAM = Path("/opt/tianyi/wbench/third_party/mega-sam")


def track(frames, weights, pose, stride, fps, effective_fps):
    scene = frames.name
    pose.parent.mkdir(parents=True, exist_ok=True)
    work = frames.parents[1]
    paths = [Path(__file__).parent, MEGASAM / "base/droid_slam"]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([*map(str, paths), os.environ["PYTHONPATH"]]),
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "OMP_NUM_THREADS": "6",
        "MKL_NUM_THREADS": "6",
        "OPENBLAS_NUM_THREADS": "6",
        "NUMEXPR_NUM_THREADS": "6",
    }
    subprocess.run(
        [
            sys.executable,
            MEGASAM / "camera_tracking_scripts/test_demo.py",
            "--datapath",
            frames,
            "--weights",
            weights / "megasam_final.pth",
            "--scene_name",
            scene,
            "--mono_depth_path",
            work / "mono",
            "--metric_depth_path",
            work / "metric",
            "--disable_vis",
            "--buffer",
            "80",
        ],
        env=env,
        cwd=work,
        check=True,
    )
    with np.load(work / "outputs" / f"{scene}_droid.npz") as result:
        trajectory = result["cam_c2w"]
        intrinsic = result["intrinsic"]
        if (
            trajectory.shape != (33, 4, 4)
            or not np.isfinite(trajectory).all()
            or not np.isfinite(intrinsic).all()
        ):
            raise ValueError(f"Invalid camera poses for {scene}")
        np.savez(
            pose,
            cam_c2w=trajectory,
            camera_centers=trajectory[:, :3, 3],
            intrinsic=intrinsic,
            stride=stride,
            original_fps=fps,
            effective_fps=effective_fps,
        )
