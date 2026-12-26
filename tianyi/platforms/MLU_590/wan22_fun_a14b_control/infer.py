"""Generate pose-controlled clips with Wan2.2-Fun A14B on MLU590."""

from functools import partial
from pathlib import Path

import torch
from videox_fun.models import wan_transformer3d

from tianyi.models.wan22_fun import generate
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_fun_rotary import grid_rotation

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan22_fun_a14b_control/config.json"
)


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    wan_transformer3d.rope_params = partial(
        wan_transformer3d.rope_params, complex_output=True
    )
    wan_transformer3d.rope_apply = grid_rotation()
    generate(
        CONFIG, device="mlu:0", placement="resident", inference_context=torch.no_grad
    )
