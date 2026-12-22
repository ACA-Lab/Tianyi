"""Generate images with NeverEnding Dream 1.22 and DPM++ SDE Karras."""

from pathlib import Path

from tianyi.models.realvis_xl_v3_0.infer import RealVisScheduler, generate
from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, device="cuda:0"):
    return load_sd15_single_file(
        config, device=device, scheduler_class=RealVisScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
