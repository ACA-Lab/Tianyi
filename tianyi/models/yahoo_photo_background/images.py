"""Center a photograph on Yahoo's 512-pixel square input."""

from pathlib import Path

from PIL import Image, ImageOps


def prepare_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((512, 512))
    dx, dy = 512 - image.width, 512 - image.height
    return ImageOps.expand(image, (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2))


def mask_path(request):
    output = Path(request["output"])
    return output.parent / "background_masks" / (output.name + ".png")
