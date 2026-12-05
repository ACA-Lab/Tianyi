"""Inpaint with SD 1.5 ControlNet on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import DDIMScheduler, StableDiffusionControlNetInpaintPipeline

from tianyi.models.controlnet_sd15_inpaint import infer
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.model import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision


def offload(pipe):
    pipe.enable_model_cpu_offload(device="mlu:0")


if __name__ == "__main__":
    set_precision()
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetInpaintPipeline,
        scheduler_class=DDIMScheduler,
        configure_offload=offload,
        variant="fp16",
    )
    run_cli(
        load,
        partial(edit, extra_inputs=infer.full_frame_inputs),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
