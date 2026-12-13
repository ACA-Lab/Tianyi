"""Run SD 1.5 Brightness ControlNet with sliced attention on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_brightness_controlnet import infer
from tianyi.models.sd15_controlnet.model import edit, load_pipeline


def configure_offload(pipe):
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=configure_offload,
    )
    run_cli(
        load,
        partial(edit, prepare_image=infer.grayscale),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
