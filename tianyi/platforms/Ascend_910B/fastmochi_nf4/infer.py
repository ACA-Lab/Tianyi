"""Generate videos with FastMochi NF4 on Ascend 910B."""

from pathlib import Path
from types import MethodType

import torch
from diffusers import MochiPipeline, MochiTransformer3DModel
from diffusers.models.normalization import RMSNorm
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.fastmochi_nf4.nf4 import round_to_nf4
from tianyi.platforms.Ascend_910B.normalization import rms_norm


def load_pipeline(config):
    root = snapshot_download(**config["checkpoint"])
    transformer = MochiTransformer3DModel.from_pretrained(
        root, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    for layer in transformer.modules():
        if isinstance(layer, torch.nn.Linear):
            round_to_nf4(layer.weight)
        elif isinstance(layer, RMSNorm) and layer.weight is None:
            layer.forward = MethodType(rms_norm, layer)
    pipe = MochiPipeline.from_pretrained(
        root, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            load_pipeline,
            Path(__file__).resolve().parents[3] / "models/fastmochi_nf4/config.json",
            device="npu:0",
        )
