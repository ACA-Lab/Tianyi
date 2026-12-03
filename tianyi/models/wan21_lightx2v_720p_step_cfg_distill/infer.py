"""Animate a reference image with the LightX2V rank-64 distillation adapter."""

from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import encode_ffv1, run_image_workflow


def set_resolution(graph, request):
    with Image.open(request["image"]) as image:
        width, height = image.size
    max_area = 320 * 512
    scale = (max_area / (width * height)) ** 0.5
    width = max(16, int(width * scale) // 16 * 16)
    height = max(16, int(height * scale) // 16 * 16)
    # A very narrow input can hit the 16-pixel minimum on its short side.
    if width * height > max_area:
        if width >= height:
            width = max_area // height // 16 * 16
        else:
            height = max_area // width // 16 * 16
    graph["7"]["inputs"].update(width=width, height=height)


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        configure_input=set_resolution,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
    )
