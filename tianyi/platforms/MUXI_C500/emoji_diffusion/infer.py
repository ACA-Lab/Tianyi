"""Generate emoji-style images on MetaX C500."""

from pathlib import Path

from tianyi.models.emoji_diffusion import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_clip_attention
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline


def load_pipeline(config):
    pipe = load_tiled_pipeline(config)
    use_clip_attention(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
