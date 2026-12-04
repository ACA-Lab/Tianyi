"""Decode the first 17 RGB frames of a 640 × 320 conditioning video."""

from itertools import islice
from pathlib import Path

import av
import folder_paths
import numpy as np
import torch


class LockedVideoFixture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING",),
                "max_frames": ("INT", {"min": 1, "default": 17}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "ltx/video"

    def load(self, video_path, max_frames):
        path = Path(folder_paths.get_input_directory()) / video_path
        with av.open(str(path)) as container:
            frames = [
                frame.to_ndarray(format="rgb24")
                for frame in islice(container.decode(video=0), max_frames)
            ]
        if len(frames) != max_frames or any(
            frame.shape != (320, 640, 3) for frame in frames
        ):
            raise ValueError(f"Expected {max_frames} frames at 640 × 320 in {path}")
        return (torch.from_numpy(np.stack(frames).astype(np.float32) / 255),)


NODE_CLASS_MAPPINGS = {"LockedVideoFixture": LockedVideoFixture}
