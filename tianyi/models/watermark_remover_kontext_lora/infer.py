"""Edit a source image at its original dimensions with the Watermark Remover LoRA."""

from pathlib import Path

from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_then_offload


def edit_at_source_size(model, request, sampling):
    with Image.open(request["image"]) as source:
        width, height = source.size
    edit(
        model,
        request,
        dict(sampling, width=width, height=height),
        prepare_image=None,
        generator_device="cpu",
    )


if __name__ == "__main__":
    run_cli(
        load_then_offload,
        edit_at_source_size,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
