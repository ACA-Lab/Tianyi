"""Prepare the author demo and score its optical-flow motion profile."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from decord import VideoReader
from PIL import Image, ImageSequence
from torch.hub import download_url_to_file
from torchvision.transforms import Resize
from torchvision.transforms._transforms_video import CenterCropVideo

POSE_URL = (
    "https://raw.githubusercontent.com/mayuelala/FollowYourPose/"
    "d5834409e6b572af7a9ef91e009675e2147820e4/pose_example/vis_ikun_pose2.mov"
)
POSE_SHA256 = "8360c8107698eb39f9d397900471a681d6c65aa4d50e7c49072e581cacec565f"
FRAME_INDICES = list(range(0, 160, 5))


def source_frames(path):
    video = VideoReader(str(path))
    frames = torch.from_numpy(video.get_batch(FRAME_INDICES).asnumpy()).float()
    frames = CenterCropVideo(512)(
        Resize(512, antialias=True)(frames.permute(3, 0, 1, 2))
    )
    return frames.permute(1, 2, 3, 0).numpy().clip(0, 255).astype(
        np.uint8
    ), 5 / video.get_avg_fps()


def output_frames(path):
    frames = []
    with Image.open(path) as gif:
        if gif.n_frames != len(FRAME_INDICES) or gif.size != (512, 512):
            raise ValueError("Expected 32 GIF frames at 512 × 512.")
        for frame in ImageSequence.Iterator(gif):
            if frame.info.get("duration") != 120:
                raise ValueError("Expected a 120 ms GIF frame interval.")
            frames.append(np.asarray(frame.convert("RGB")))
    return frames, 0.12


def motion_profile(frames, interval):
    gray = [
        cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
            (256, 256),
            interpolation=cv2.INTER_AREA,
        )
        for frame in frames
    ]
    speeds = []
    for previous, current in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        speeds.append(float(np.linalg.norm(flow, axis=2).mean()) / interval)
    return np.array(speeds)


def score(pose, generated):
    source, source_dt = source_frames(pose)
    output, output_dt = output_frames(generated)
    # Keep the same seven transitions as the original motion benchmark.
    source_speed = motion_profile(source[:8], source_dt)
    output_speed = motion_profile(output[:8], output_dt)
    if source_speed.std() == 0 or output_speed.std() == 0:
        raise ValueError("Pearson correlation requires nonconstant motion profiles.")
    return {
        "pearson_r": float(np.corrcoef(source_speed, output_speed)[0, 1]),
        "source_frame_indices": FRAME_INDICES[:8],
        "source_dt_seconds": source_dt,
        "output_dt_seconds": output_dt,
        "source_motion_speed_px_s": source_speed.tolist(),
        "output_motion_speed_px_s": output_speed.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    pose = args.work_dir / "vis_ikun_pose2.mov"
    if args.command == "prepare":
        args.work_dir.mkdir(parents=True, exist_ok=True)
        download_url_to_file(POSE_URL, str(pose), hash_prefix=POSE_SHA256)
    else:
        result = score(pose, args.work_dir / "generated.gif")
        (args.work_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["pearson_r"])


if __name__ == "__main__":
    main()
