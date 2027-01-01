"""Generate images with the CandyPunk embedding on MetaX C500."""

from pathlib import Path

from tianyi.models.candy_punk import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import clip_attention, configure_sd21


def load_pipeline(config):
    pipe = infer.load_pipeline({**config, "base_weight_format": "safetensors"})
    return configure_sd21(pipe, clip_attention)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
