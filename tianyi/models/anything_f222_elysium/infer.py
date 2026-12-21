"""Generate Anything F222 Elysium images with Euler sampling."""

from functools import partial
from pathlib import Path

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def load_model(config, *, device):
    return load_sd15_single_file(
        config, device=device, scheduler_class=EulerDiscreteScheduler
    )


def main(device="cuda:0"):
    config = Path(__file__).with_name("config.json")
    run_cli(partial(load_model, device=device), config, __doc__)


if __name__ == "__main__":
    main()
