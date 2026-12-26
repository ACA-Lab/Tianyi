from functools import partial
from pathlib import Path

import torch

from tianyi.models.flux1_fill_dev.infer import load_pipeline
from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[3] / "models/flux1_fill_dev/config.json"
    with cpu_generator():
        run_cli(
            partial(load_pipeline, device="npu:0"),
            partial(edit_full_frame, generator_device="cpu", mask_mode="RGB"),
            config,
            "Edit the full frame with FLUX.1 Fill Dev.",
        )
