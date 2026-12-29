"""Run the Alexandra Chando LoRA with Z-Image-Turbo on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_alexandra_chando import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    run_cli(partial(infer.load_pipeline, offload_device="npu"), config, __doc__)
