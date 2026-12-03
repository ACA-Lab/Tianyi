"""Read a batch of numbered RGB guide frames for the native LTX loader."""

from pathlib import Path

import folder_paths
import numpy as np
import torch
from PIL import Image


class DavisUpscaleGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING",),
                "width": ("INT", {"min": 1}),
                "height": ("INT", {"min": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "ltx/upscale"

    def load(self, folder, width, height):
        paths = sorted(
            (Path(folder_paths.get_input_directory()) / folder).glob("*.png")
        )
        if len(paths) != 17:
            raise ValueError(f"{folder} must contain 17 guide frames")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"{path} must be {width}×{height}")
                frames.append(
                    torch.from_numpy(
                        np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                    )
                )
        return (torch.stack(frames),)


NODE_CLASS_MAPPINGS = {"DavisUpscaleGuide": DavisUpscaleGuide}
