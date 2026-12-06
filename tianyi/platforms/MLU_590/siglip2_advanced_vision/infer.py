"""Encode images and captions with Advanced Vision SigLIP2 on MLU590."""

from transformers.integrations import deepspeed

from tianyi.models.siglip2_advanced_vision import infer
from tianyi.platforms.MLU_590.precision import set_precision

encode_images = infer.encode_images
encode_text = infer.encode_text


def load():
    # The plain Transformers loader does not use ZeRO.
    deepspeed.is_deepspeed_available = lambda: False
    set_precision()
    return infer.load(device="mlu:0")


if __name__ == "__main__":
    infer.main(load)
