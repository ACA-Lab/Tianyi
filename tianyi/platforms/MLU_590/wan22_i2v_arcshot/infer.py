"""Run the high-noise ArcShot LoRA with Wan2.2 I2V on MLU590."""

from unittest.mock import patch

import comfy.model_management as mm

from tianyi.models.wan22_i2v_arcshot.infer import main
from tianyi.platforms.MLU_590.comfy_wan_attention import enable_contiguous_attention
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    # Nine temporal slices of 30 x 30 patches at 480 x 480.
    enable_contiguous_attention((40, 8100, 128), flash_only=True)
    # ComfyUI builds the rotary grid with FP64 linspace, unsupported on MLU.
    with patch.object(mm, "supports_fp64", return_value=False):
        main()
