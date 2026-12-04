"""Expose a prepared Qwen tensor to the BindWeave workflow."""

from pathlib import Path

import folder_paths
import torch


class LoadQwenFeature:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "polarity": (["positive", "negative"],),
                "feature_path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("QWENVL_EMBEDS",)
    FUNCTION = "load"
    CATEGORY = "BindWeave/Features"

    def load(self, polarity, feature_path):
        source = Path(folder_paths.get_input_directory()) / Path(feature_path).name
        return (torch.load(source, map_location="cpu", weights_only=True),)


NODE_CLASS_MAPPINGS = {"M291LoadQwenVLFeature": LoadQwenFeature}
