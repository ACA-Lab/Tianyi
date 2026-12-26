"""Generate images from low-resolution tile conditions on MLU590."""

from functools import partial

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import load_archive_pipeline
from tianyi.models.xinsir_tile_sdxl.infer import CONFIG, generate
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(partial(load_archive_pipeline, device="mlu:0"), generate, CONFIG, __doc__)
