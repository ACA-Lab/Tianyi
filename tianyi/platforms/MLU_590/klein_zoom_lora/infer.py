"""Zoom into a highlighted region with the FLUX.2 Klein 4B LoRA."""

import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.flux2_klein.lora import edit, load_prefixed_lora
    from tianyi.models.image_to_image import run_cli
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_prefixed_lora, offload_device="mlu:0", cpu_threads=4),
        partial(edit, thumbnail=True),
        models / "klein_zoom_lora/config.json",
        __doc__,
    )
