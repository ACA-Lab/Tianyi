"""Generate 1536 × 1536 images with FLUX Fusion DS on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.flux_fusion_ds_v0_fp8.infer import load_pipeline
from tianyi.platforms.MLU_590.flux_joint_attention import run


def load_on_mlu(config):
    torch.set_num_threads(4)
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/flux_fusion_ds_v0_fp8/config.json"
    )
    run(config, __doc__, fuse_scale=True, loader=load_on_mlu)
