"""Generate a microscopy-style image on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained


def load_pipeline(config):
    pipe = load_pretrained(config)

    from . import conditioning, layers
    from .attention import AttentionProcessor

    conditioning.install(pipe)
    layers.install(pipe)
    pipe.unet.set_attn_processor(AttentionProcessor())
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "microscopic_diffusion/config.json", __doc__)
