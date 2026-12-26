"""Generate an image from an MLSD line map with ControlNet v1.1 on MLU590."""

from functools import partial
from pathlib import Path

from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.sd_initial_noise import generate_with_cuda_noise

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/controlnet_sd15_mlsd_coco25/config.json"
)


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        lines = source.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
    image = generate_with_cuda_noise(
        pipe,
        request["prompt"],
        image=lines,
        seed=request["seed"],
        generator_device="mlu:0",
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main():
    configure()
    from diffusers.schedulers.scheduling_unipc_multistep_mlu import (
        UniPCMultistepScheduler,
    )

    from tianyi.models.sd15_controlnet.coco import load_pipeline

    run_cli(
        partial(load_pipeline, device="mlu:0", scheduler_class=UniPCMultistepScheduler),
        generate,
        CONFIG,
        __doc__,
    )


if __name__ == "__main__":
    main()
