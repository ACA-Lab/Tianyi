"""Generate images with OpenFLUX.1 FP8 on MLU590."""

from pathlib import Path

from comfy import options

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/openflux_1_fp8"

if __name__ == "__main__":
    options.enable_args_parsing()
    run_workflow(
        MODEL,
        __doc__,
        prompt_node="4",
        seed_node="9",
        save_node="11",
        configure=set_precision,
    )
