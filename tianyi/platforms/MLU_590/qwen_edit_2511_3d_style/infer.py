"""Apply the Qwen Image Edit 2511 3D Style LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("transformer_engine", "xformers", "mistral_common"):
        sys.modules[backend] = None

    import accelerate.hooks
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb, load_single

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    move = partial(accelerate.hooks.set_module_tensor_to_device, clear_cache=False)

    def edit(pipe, request, sampling):
        with patch.object(accelerate.hooks, "set_module_tensor_to_device", move):
            edit_rgb(pipe, request, sampling)

    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_edit_2511_3d_style/config.json"
    )
    run_cli(
        partial(load_single, base=EDIT_2511, offload_device="mlu:0"),
        edit,
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
