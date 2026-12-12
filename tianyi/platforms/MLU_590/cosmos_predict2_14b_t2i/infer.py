"""Generate images with Cosmos Predict2 14B on two MLU590 cards."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/cosmos_predict2_14b_t2i/config.json"
)


if __name__ == "__main__":
    sys.modules.update(
        deepspeed=None, xformers=None, transformer_engine=None, apex=None
    )
    from tianyi.models.cosmos_predict2_14b_t2i.infer import load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0", text_device="mlu:1"),
        CONFIG,
        __doc__,
    )
