"""Generate images with FLUX.1 Schnell–Dev merged FP8 on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow
from tianyi.platforms.MLU_590.flux_schnell_dev_merged_fp8.compat import (
    install_layout_compat,
)

MODEL = Path(__file__).resolve().parents[3] / "models/flux_schnell_dev_merged_fp8"


def configure():
    from comfy.ops import disable_weight_init

    disable_weight_init.RMSNorm.mlu_use_torch26_rms = True
    install_layout_compat()


if __name__ == "__main__":
    run_workflow(
        MODEL,
        __doc__,
        prompt_node="2",
        seed_node="5",
        save_node="7",
        configure=configure,
    )
