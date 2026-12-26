"""Load SCAIL reference and pose images as normalized ComfyUI tensors."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


class SCAILPreviewPose:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"directory": ("STRING",), "reference": ("STRING",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    FUNCTION = "load"
    CATEGORY = "image"

    def load(self, directory, reference):
        files = sorted(Path(directory).glob("frame_*.png"))
        if len(files) != 33:
            raise ValueError(f"Expected 33 pose frames, found {len(files)}")
        frames = np.stack([read_rgb(path) for path in files])
        return torch.from_numpy(frames), torch.from_numpy(read_rgb(reference)[None])


NODE_CLASS_MAPPINGS = {"SCAILPreviewPose": SCAILPreviewPose}
