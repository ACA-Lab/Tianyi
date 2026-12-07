"""Upscale a grayscale CT image with the LIDC-normal Real-ESRGAN checkpoint."""

import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.sr_cli import main


def load_model(*, device=None):
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan.utils import RealESRGANer

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    net = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4
    )
    return RealESRGANer(
        scale=4,
        model_path=hf_hub_download(**config["checkpoint"]),
        model=net,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=True,
        gpu_id=0,
        device=device,
    )


def upscale(model, image):
    pixels, _ = model.enhance(np.asarray(image.convert("L")), outscale=4)
    return Image.fromarray(pixels)


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
