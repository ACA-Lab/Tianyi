"""Generate video from a reference image with MAGREF Wan2.1 I2V Q6_K."""

from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_image_to_video


def pack_reference(image, _request):
    image = image.resize((512, 512), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (1024, 512))
    canvas.paste(image, (0, 0))
    canvas.paste(image, (512, 0))
    return canvas


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="16",
        prepare_image=pack_reference,
    )
