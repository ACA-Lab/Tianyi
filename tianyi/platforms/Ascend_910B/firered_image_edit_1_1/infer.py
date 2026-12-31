"""Edit one reference image with FireRed Image Edit 1.1 on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers.models.normalization import RMSNorm

from tianyi.models.firered_image_edit_1_1.infer import load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.normalization import rms_norm
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, real_rope

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/firered_image_edit_1_1/config.json"
    )
    with real_rope(), edit_noise(), patch.object(RMSNorm, "forward", rms_norm):
        run_cli(partial(load_pipeline, device="npu:0"), edit, config, __doc__)
