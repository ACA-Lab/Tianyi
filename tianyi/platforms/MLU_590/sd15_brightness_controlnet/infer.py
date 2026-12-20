"""Condition Stable Diffusion 1.5 on a grayscale image on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def offload(pipe):
    pipe.enable_model_cpu_offload(device="mlu", gpu_id=0)
    # The A100 pipeline also finishes with sliced attention.
    pipe.enable_attention_slicing()


if __name__ == "__main__":
    prepare_runtime()
    from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    from tianyi.models.sd15_brightness_controlnet import infer
    from tianyi.models.sd15_controlnet.model import edit, load_pipeline

    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=offload,
    )
    run_cli(
        load,
        partial(edit, prepare_image=infer.grayscale),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
