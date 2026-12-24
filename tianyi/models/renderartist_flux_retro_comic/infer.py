"""Generate an image with the FLUX Retro Comic LoRA."""

from pathlib import Path

from diffusers import DEISMultistepScheduler

from tianyi.models import diffusion_lora
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = diffusion_lora.load_pipeline(config)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["adapter_scale"]]
    )
    pipe.scheduler = DEISMultistepScheduler.from_config(
        pipe.scheduler.config, prediction_type="flow_prediction", use_flow_sigmas=True
    )
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
