"""Reconstruct an RGB image and save its Emu3.5 token indices on MLU590."""

from functools import partial

from tianyi.models.emu35_vision_tokenizer import infer
from tianyi.platforms.MLU_590.precision import set_precision

reconstruct = partial(infer.reconstruct, device="mlu:0")


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    infer.main(load_model, reconstruct, __doc__)
