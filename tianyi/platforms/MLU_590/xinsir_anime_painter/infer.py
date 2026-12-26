"""Generate images from Anime Painter scribbles on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.xinsir_anime_painter.projection import (
    control_projection,
    separate_bias,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/xinsir_anime_painter/config.json"


def load_pipeline(config):
    from tianyi.models.xinsir_anime_painter.infer import load_anime_painter

    # Diffusers 0.39 upcasts the VAE and latents together before decoding.
    pipe = load_anime_painter(config, device="mlu:0", upcast_vae=False)
    control = pipe.controlnet
    embedding = control.controlnet_cond_embedding
    for layer in (control.conv_in, embedding.conv_in, *embedding.blocks):
        separate_bias(layer)
    embedding.conv_out.forward = control_projection(embedding.conv_out)
    return pipe


if __name__ == "__main__":
    configure()
    from tianyi.models.xinsir_anime_painter.infer import generate

    run_cli(load_pipeline, generate, CONFIG, __doc__)
