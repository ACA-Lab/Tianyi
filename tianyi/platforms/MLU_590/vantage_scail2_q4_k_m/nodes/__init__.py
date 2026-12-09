"""Load the aligned RGB and pose frames for SCAIL-2."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def read_batch(folder):
    frames = sorted(folder.glob("frame_*.png"))
    if len(frames) != 33:
        raise ValueError(f"Expected 33 aligned frames in {folder}, found {len(frames)}")
    return torch.from_numpy(np.stack([read_image(path) for path in frames]))


class UniformBatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sample_dir": ("STRING",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("driving", "first_frame", "reference", "pose", "prompt")
    FUNCTION = "load"
    CATEGORY = "video"

    def load(self, sample_dir):
        root = Path(sample_dir)
        driving = read_batch(root / "driving")
        pose = read_batch(root / "pose")
        reference = torch.from_numpy(read_image(root / "reference.png")[None])
        prompt = (root / "prompt.txt").read_text().strip()
        prompt += " Preserve the character appearance of the reference image."
        return driving, driving[:1], reference, pose, prompt


NODE_CLASS_MAPPINGS = {"SCAILUniformBatch": UniformBatch}
