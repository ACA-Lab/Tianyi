"""Read the 17 decoded RGB guide frames used by the LTX restoration sampler."""

from pathlib import Path

import folder_paths
import numpy as np
import torch
from PIL import Image


class RestorationFrames:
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
        if len(paths) != 17:
            raise ValueError(f"Expected 17 guide frames in {folder}, got {len(paths)}")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(
                    torch.from_numpy(
                        np.asarray(image.convert("RGB"), dtype=np.float32) / 255
                    )
                )
        return (torch.stack(frames),)


NODE_CLASS_MAPPINGS = {"LTXRestorationFrames": RestorationFrames}
