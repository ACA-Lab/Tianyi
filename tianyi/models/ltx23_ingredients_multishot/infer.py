"""Generate a multishot video from an LTX Ingredients reference sheet."""

from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.comfy_video import run_image_to_video


def pad_reference(image, _request):
    return ImageOps.pad(image, (768, 512), method=Image.Resampling.LANCZOS)


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        prepare_image=pad_reference,
    )
