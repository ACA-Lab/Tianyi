"""Generate an OpenNiji illustration on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run

if __name__ == "__main__":
    run(
        "open_niji",
        __doc__,
        loader=load_pretrained,
        generate_image_fn=generate_from_first_draw,
    )
