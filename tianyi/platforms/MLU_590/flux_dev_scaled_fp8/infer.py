"""Generate images with FLUX.1 Dev scaled FP8 on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow
from tianyi.platforms.MLU_590.comfy_fp8 import enable_fp8_casts
from tianyi.platforms.MLU_590.flux_schnell_dev_merged_fp8.infer import (
    configure as configure_flux,
)

MODEL = Path(__file__).resolve().parents[3] / "models/flux_dev_scaled_fp8"


def configure():
    import comfy.float
    import comfy.model_management

    configure_flux()
    enable_fp8_casts(comfy.model_management, comfy.float)


if __name__ == "__main__":
    run_workflow(
        MODEL,
        __doc__,
        prompt_node="4",
        seed_node="9",
        save_node="11",
        configure=configure,
    )
