"""Use a grayscale source as the brightness ControlNet condition for SD 1.5."""

from functools import partial
from pathlib import Path

from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.model import edit, load_pipeline


def configure_offload(pipe):
    pipe.enable_xformers_memory_efficient_attention()
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()


def grayscale(image, sampling):
    return image.convert("L")


if __name__ == "__main__":
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=configure_offload,
    )
    run_cli(
        load,
        partial(edit, prepare_image=grayscale),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
