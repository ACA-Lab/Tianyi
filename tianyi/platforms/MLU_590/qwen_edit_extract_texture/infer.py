"""Extract a texture with Qwen Image Edit 2509 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    for backend in ("transformer_engine", "deepspeed", "xformers"):
        sys.modules[backend] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.qwen_edit_lora import edit_rgb, load_single

    torch.mlu.set_device(0)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_edit_extract_texture/config.json"
    )
    run_cli(
        partial(load_single, cpu_threads=None, offload_device="mlu:0"),
        partial(edit_rgb, image_list=True),
        config,
        __doc__,
    )
