"""Edit the fixture with ControlNet 1.1 InstructPix2Pix on SD 1.5."""

from functools import partial
from pathlib import Path

from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.model import edit, load_pipeline

if __name__ == "__main__":
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
    )
    run_cli(load, edit, Path(__file__).with_name("config.json"), __doc__)
