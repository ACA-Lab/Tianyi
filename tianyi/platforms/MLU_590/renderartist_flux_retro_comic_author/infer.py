"""Generate an image with the FLUX Retro Comic LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590 import flux_dev_lora


def load_pipeline(config):
    pipe = flux_dev_lora.load_pipeline(config)

    from diffusers import DEISMultistepScheduler

    pipe.scheduler = DEISMultistepScheduler.from_config(
        pipe.scheduler.config, prediction_type="flow_prediction", use_flow_sigmas=True
    )
    return pipe


if __name__ == "__main__":
    model = (
        Path(__file__).resolve().parents[3]
        / "models/renderartist_flux_retro_comic_author"
    )
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
