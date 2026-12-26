"""Generate images from anime lineart conditions on MLU590."""

from functools import partial
from pathlib import Path

from diffusers.schedulers.scheduling_unipc_multistep_mlu import (
    UniPCMultistepScheduler,
)

from tianyi.models.controlnet_sd15_lineart_anime_toonout25 import infer
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0", scheduler_class=UniPCMultistepScheduler),
        partial(generate, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
