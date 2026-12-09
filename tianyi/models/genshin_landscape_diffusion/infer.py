"""Run Genshin Landscape Diffusion on a CUDA GPU."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.stable_diffusion import use_cpu_text
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return use_cpu_text(load_sd(config))


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
