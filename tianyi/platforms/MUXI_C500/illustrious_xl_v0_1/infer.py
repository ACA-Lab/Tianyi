"""Generate illustrations with Illustrious XL v0.1 on MetaX C500."""

from pathlib import Path

from tianyi.models.illustrious_xl_v0_1 import infer
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


def load_pipeline(config):
    pipe = infer.load_pipeline(config, upcast_vae=True)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
