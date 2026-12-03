"""Read a prepared MergeGreen guide as a ComfyUI image batch."""

from pathlib import Path

import folder_paths
import numpy as np
import torch


class MergeGreenGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": ("STRING",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "video"

    def load(self, file):
        path = Path(folder_paths.get_input_directory()) / file
        return (torch.from_numpy(np.load(path, allow_pickle=False)),)


NODE_CLASS_MAPPINGS = {"MergeGreenGuide": MergeGreenGuide}
