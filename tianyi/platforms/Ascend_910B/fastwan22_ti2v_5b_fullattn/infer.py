"""Generate FastWan2.2 clips with the three-step DMD sampler on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.fastwan22_ti2v_5b_fullattn import infer
from tianyi.models.fastwan_dmd import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        run_cli(
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            attention_backend="TORCH_SDPA",
        )
