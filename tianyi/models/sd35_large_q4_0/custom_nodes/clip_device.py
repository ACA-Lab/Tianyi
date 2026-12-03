"""Run the SD3 text encoders on the second visible GPU."""

import torch


class TextEncoderDevice:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"clip": ("CLIP",), "device_index": ("INT", {"default": 1})}
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "place"
    CATEGORY = "loaders"

    def place(self, clip, device_index):
        clip = clip.clone()
        clip.patcher.load_device = torch.device("cuda", device_index)
        clip.patcher.offload_device = torch.device("cpu")
        clip.load_model()
        return (clip,)


NODE_CLASS_MAPPINGS = {"TianyiTextEncoderDevice": TextEncoderDevice}
