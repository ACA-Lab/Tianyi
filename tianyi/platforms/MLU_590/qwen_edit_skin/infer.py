"""Restore skin detail in an RGB image using Qwen Image Edit 2509 on MLU590."""

import sys
from functools import partial, wraps
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from accelerate import hooks

    from tianyi.models.qwen_edit_skin import infer

    move = hooks.set_module_tensor_to_device

    @wraps(move)
    def move_weight(*args, **kwargs):
        kwargs["clear_cache"] = False
        return move(*args, **kwargs)

    hooks.set_module_tensor_to_device = move_weight
    set_precision()
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
