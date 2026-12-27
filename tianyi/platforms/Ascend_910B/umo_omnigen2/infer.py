"""Apply UMO edits with OmniGen2 on one Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.umo_omnigen2 import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline(config):
    use_fp32()
    pipe = infer.load_pipeline(config, device="npu:0")
    # The VAE draws from one NPU stream across all images.
    torch.npu.manual_seed(42)
    return pipe


if __name__ == "__main__":
    with cpu_generator():
        infer.run_cli(
            load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
