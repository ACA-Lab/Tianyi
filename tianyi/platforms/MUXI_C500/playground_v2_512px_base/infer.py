"""Generate 512px images with Playground v2 Base on MetaX C500."""

from pathlib import Path

from tianyi.models import stable_diffusion_xl
from tianyi.models.playground_v2_512px_base import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._clip_attention import use_rounded_clip_weights


def load_pipeline(config):
    pipe = stable_diffusion_xl.load_pipeline(config)
    use_rounded_clip_weights(pipe.text_encoder.text_model.encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
