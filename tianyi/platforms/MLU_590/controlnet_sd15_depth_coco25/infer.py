"""Generate images from Depth Anything V2 conditions on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.platforms.MLU_590.controlnet_sd15_depth_coco25.runtime import configure


def main():
    configure()
    from diffusers.schedulers.scheduling_unipc_multistep_mlu import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.controlnet_sd15_depth_coco25 import infer
    from tianyi.models.image_to_image import run_cli
    from tianyi.models.sd15_controlnet.coco import generate, load_pipeline

    run_cli(
        partial(load_pipeline, device="mlu:0", scheduler_class=UniPCMultistepScheduler),
        partial(generate, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
