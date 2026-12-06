"""Run Ligne Claire Anime Diffusion on MetaX C500."""

from pathlib import Path

from tianyi.models.ligne_claire_anime_diffusion import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
