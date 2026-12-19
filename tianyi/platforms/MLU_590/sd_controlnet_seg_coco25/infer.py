"""Generate an image from a color-coded segmentation map on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.sdxl_philox import patch_first_draw


def generate(pipe, request, sampling):
    from tianyi.models.sd15_controlnet.coco import generate as sample

    with patch_first_draw(pipe):
        sample(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    configure()
    from diffusers.schedulers.scheduling_unipc_multistep_mlu import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.image_to_image import run_cli
    from tianyi.models.sd15_controlnet.coco import load_pipeline

    config = Path(__file__).resolve().parents[3] / "models/sd_controlnet_seg_coco25"
    run_cli(
        partial(load_pipeline, device="mlu:0", scheduler_class=UniPCMultistepScheduler),
        generate,
        config / "config.json",
        __doc__,
    )
