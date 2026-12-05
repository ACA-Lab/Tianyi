"""Edit images with ControlNet InstructPix2Pix on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import StableDiffusionControlNetPipeline
from diffusers.schedulers.scheduling_unipc_multistep_mlu import UniPCMultistepScheduler

from tianyi.models.controlnet_sd15_instructpix2pix import infer
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.model import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision


def offload(pipe):
    pipe.enable_model_cpu_offload(device="mlu", gpu_id=0)


if __name__ == "__main__":
    set_precision()
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=offload,
    )
    run_cli(load, edit, Path(infer.__file__).with_name("config.json"), __doc__)
