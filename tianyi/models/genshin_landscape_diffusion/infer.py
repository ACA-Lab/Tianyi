"""Generate images with Genshin Landscape Diffusion."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.stable_diffusion import use_cpu_text
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device):
    return use_cpu_text(load_sd(config, device=device))


def main(device="cuda:0"):
    load = partial(load_pipeline, device=device)
    run_cli(load, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
