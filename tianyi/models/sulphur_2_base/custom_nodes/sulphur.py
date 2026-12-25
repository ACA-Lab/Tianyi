"""Release the text encoder after each prompt on A100."""

import torch
from comfy.model_management import unload_all_models
from nodes import CLIPTextEncode


class EncodeAndOffload(CLIPTextEncode):
    def encode(self, clip, text):
        conditioning = super().encode(clip, text)
        unload_all_models()
        torch.cuda.empty_cache()
        return conditioning


NODE_CLASS_MAPPINGS = {
    "M985CLIPTextEncodeAndOffload": (
        EncodeAndOffload if torch.cuda.is_available() else CLIPTextEncode
    )
}
