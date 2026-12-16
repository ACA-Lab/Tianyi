"""Generate pixel art with PixelArtRedmond on MLU590."""

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sdxl_philox import (
    generate_from_first_draw,
    load_pipeline,
    run,
)


def load_pixelart(config):
    pipe = load_pipeline(config)
    use_centered_group_norm(pipe.unet, compensate=True)
    return pipe


if __name__ == "__main__":
    run(
        "pixelart_redmond",
        __doc__,
        loader=load_pixelart,
        generate_image_fn=generate_from_first_draw,
    )
