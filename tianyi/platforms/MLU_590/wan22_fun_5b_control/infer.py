"""Generate pose-controlled image-to-video clips with Wan2.2-Fun-5B on MLU590."""

from functools import partial
from pathlib import Path

import torch
from accelerate import hooks

from tianyi.models.wan22_fun import generate
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/wan22_fun_5b_control/config.json"

if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    # Preserve the original offload hooks without clearing the cache on each transfer.
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    generate(CONFIG, device="mlu:0", inference_context=torch.no_grad)
