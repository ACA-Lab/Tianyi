"""Generate images from MiDaS depth maps on MLU590."""

from functools import partial

from tianyi.models.image_to_image import run_cli
from tianyi.models.midas_depth import generate
from tianyi.models.xinsir_depth_sdxl.infer import CONFIG, load_components
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_components, device="mlu:0"),
        partial(generate, generator_device="cpu"),
        CONFIG,
        __doc__,
    )
