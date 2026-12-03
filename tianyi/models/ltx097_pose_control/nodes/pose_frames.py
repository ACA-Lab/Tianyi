"""Load a sequence of DWPose guides for the LTX in-context sampler."""

from pathlib import Path

import folder_paths
import numpy as np
import torch
from PIL import Image


class PoseFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "image"

    def load(self, folder):
        paths = sorted(
            (Path(folder_paths.get_input_directory()) / folder).glob("*.png")
        )
        if len(paths) != 33:
            raise ValueError(f"Expected 33 pose maps in {folder}, found {len(paths)}")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((576, 320), Image.Resampling.BICUBIC)
            frames.append(torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255))
        return (torch.stack(frames),)


NODE_CLASS_MAPPINGS = {"LTXPoseFrames": PoseFrames}
