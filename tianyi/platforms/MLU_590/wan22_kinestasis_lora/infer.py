"""Generate video with the Wan2.2 Kinestasis LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import torch
    import torch_mlu  # noqa: F401
    from diffusers.utils import export_to_video

    from tianyi.models.wan22_kinestasis_lora import infer

    torch.mlu.set_device(0)
    run_cli(
        partial(infer.load_pipeline, threads=8),
        Path(infer.__file__).with_name("config.json"),
        save_video=export_to_video,
        offload_device="mlu:0",
    )
