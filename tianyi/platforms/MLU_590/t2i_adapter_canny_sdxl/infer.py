"""Run the SDXL Canny T2I-Adapter on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.t2i_adapter_canny_sdxl.infer import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/t2i_adapter_canny_sdxl/config.json"
)

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, device="mlu:0"),
        CONFIG,
        __doc__,
    )
