"""Generate anime illustrations with Anything v4.0."""

from functools import partial
from pathlib import Path

from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def main(device="cuda:0"):
    run_cli(
        partial(
            load_sd15_single_file,
            scheduler_class=DPMSolverMultistepScheduler,
            device=device,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
