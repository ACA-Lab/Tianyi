"""Encode an image into VQGAN codebook indices and reconstruct the 256-pixel crop."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from huggingface_hub import snapshot_download
from modeling_flax_vqgan import VQModel
from PIL import Image, ImageOps

from tianyi.models.sr_cli import main


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = snapshot_download(**config["model"])
    with jax.default_device(jax.devices("gpu")[0]):
        return VQModel.from_pretrained(path)


def fit(image):
    return ImageOps.fit(
        image.convert("RGB"), (256, 256), method=Image.Resampling.LANCZOS
    )


def reconstruct(model, image):
    pixels = np.asarray(fit(image), dtype=np.float32) / 255
    _, codes = model.encode(jnp.asarray(pixels[None]), params=model.params)
    result = np.asarray(model.decode_code(codes, params=model.params)[0]).clip(0, 1)
    return Image.fromarray((result * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
