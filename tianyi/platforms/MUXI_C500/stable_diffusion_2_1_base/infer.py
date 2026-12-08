"""Generate images with Stable Diffusion 2.1 Base on MetaX C500."""

from pathlib import Path

from tianyi.models.stable_diffusion_2_1_base import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._clip_attention import use_causal_sdpa


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_causal_sdpa(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
