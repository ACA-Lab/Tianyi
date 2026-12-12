"""Generate images with Manojb SD 2.1 Base on MLU590."""

from pathlib import Path

from comfy import options

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/manojb_sd21_base"

if __name__ == "__main__":
    options.enable_args_parsing()
    run_workflow(
        MODEL,
        __doc__,
        prompt_node="2",
        seed_node="5",
        save_node="7",
        configure=set_precision,
    )
