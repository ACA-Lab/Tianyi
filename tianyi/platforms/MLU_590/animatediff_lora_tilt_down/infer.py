"""Generate video with AnimateDiff Motion LoRA Tilt Down on MLU590."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_lora_tilt_down/config.json"
    )
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        config,
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=torch.no_grad,
    )
