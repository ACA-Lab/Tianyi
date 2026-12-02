"""Run SSD-1B on a CUDA GPU."""

from pathlib import Path

from tianyi.models.stable_diffusion_xl import load_pipeline as load_xl_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    pipe = load_xl_pipeline(config, device)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
