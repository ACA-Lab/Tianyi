"""Generate images with NeverEnding Dream 1.22 on MetaX C500."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.realvis_xl_v3_0.infer import RealVisScheduler, generate


def load_pipeline(config):
    return load_sd15_single_file(
        config, scheduler_class=RealVisScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
