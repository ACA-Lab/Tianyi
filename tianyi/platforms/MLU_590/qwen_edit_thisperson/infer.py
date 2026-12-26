"""Edit a 512 × 512 image with the ThisPerson LoRA on MLU590."""

import sys
from functools import partial, wraps
from inspect import signature
from pathlib import Path
from unittest.mock import patch

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/qwen_edit_thisperson/config.json"


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import torch_mlu  # noqa: F401
    from accelerate import hooks

    from tianyi.models.qwen_edit_lora import edit_rgb, load_single

    move = hooks.set_module_tensor_to_device
    parameters = signature(move)

    @wraps(move)
    def move_weight(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.arguments["clear_cache"] = False
        return move(*bound.args, **bound.kwargs)

    def edit(pipe, request, sampling):
        with patch.object(hooks, "set_module_tensor_to_device", move_weight):
            edit_rgb(pipe, request, sampling, size=(512, 512))

    run_cli(
        partial(load_single, cpu_threads=None, offload_device="mlu:0"),
        edit,
        CONFIG,
        __doc__,
    )


if __name__ == "__main__":
    main()
