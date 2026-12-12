"""Generate a video from Canny edge maps with CogVideoX 2B on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

# Keep the author's PyTorch attention in the vendor image.
sys.modules["xformers"] = None
sys.modules["transformer_engine"] = None


def load_pipeline(config):
    from tianyi.models.cogvideox_canny_controlnet import infer

    set_precision()
    return infer.load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    from tianyi.models.cogvideox_canny_controlnet.infer import main

    main(load_pipeline)
