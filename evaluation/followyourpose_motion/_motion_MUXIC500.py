"""Score seven benchmark transitions and report the full motion trace separately."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from decord import VideoReader
from PIL import Image, ImageSequence
from torchvision.transforms import Resize
from torchvision.transforms._transforms_video import CenterCropVideo

from .evaluate import motion_profile


def score(pose, generated):
    video = VideoReader(str(pose))
    indices = list(range(0, 160, 5))
    frames = torch.from_numpy(video.get_batch(indices).asnumpy()).float()
    resized = Resize(512, antialias=True)(frames.permute(3, 0, 1, 2))
    source = CenterCropVideo(512)(resized).permute(1, 2, 3, 0)
    with Image.open(generated) as gif:
        if gif.n_frames != 32 or gif.size != (512, 512):
            raise ValueError("Expected 32 decoded frames at 512 × 512")
        output = []
        for frame in ImageSequence.Iterator(gif):
            if frame.info["duration"] != 120:
                raise ValueError("Expected the original 120 ms GIF frames")
            output.append(np.asarray(frame.convert("RGB")))
    source_dt = 5 / video.get_avg_fps()
    first = motion_profile(source.numpy().clip(0, 255).astype(np.uint8), source_dt)
    second = motion_profile(output, 0.12)

    def profile(n):
        a, b = first[:n], second[:n]
        if a.std() == 0 or b.std() == 0:
            raise ValueError(
                "Pearson correlation requires nonconstant motion profiles."
            )
        return {
            "pearson_r": float(np.corrcoef(a, b)[0, 1]),
            "source_frame_indices": indices[: n + 1],
            "source_dt_seconds": source_dt,
            "output_dt_seconds": 0.12,
            "source_motion_speed_px_s": a.tolist(),
            "output_motion_speed_px_s": b.tolist(),
        }

    return {"primary_7": profile(7), "diagnostic_31": profile(31)}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path("/outputs")
    result = score(root / "vis_ikun_pose2.mov", root / "generated.gif")
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["primary_7"]["pearson_r"])
