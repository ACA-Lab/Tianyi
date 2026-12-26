"""Generate images with Cool Japan Diffusion 2.1.0 on MetaX C500."""

from pathlib import Path

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._clip_attention import use_causal_sdpa


def load_pipeline(config):
    pipe = load_sd(config)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    use_causal_sdpa(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
