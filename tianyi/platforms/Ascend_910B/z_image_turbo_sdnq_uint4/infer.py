"""Generate an image with Z-Image-Turbo SDNQ on Ascend 910B."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


def main():
    use_fp32()
    # SDNQ chooses its device, dtype and kernels at import time.
    os.environ.update(
        SDNQ_DEVICE="npu", SDNQ_DTYPE="bfloat16", SDNQ_USE_TORCH_COMPILE="0"
    )
    from tianyi.models.z_image_turbo_sdnq_uint4.infer import load_pipeline

    models = Path(__file__).resolve().parents[3] / "models"
    config = models / "z_image_turbo_sdnq_uint4" / "config.json"
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__)


if __name__ == "__main__":
    main()
