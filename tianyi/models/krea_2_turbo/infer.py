"""Generate images with Krea 2 Turbo at 1024 × 1024."""

from pathlib import Path

from tianyi.models.krea2_native import load_base
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_base(config)
    pipe.vae.float()
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
