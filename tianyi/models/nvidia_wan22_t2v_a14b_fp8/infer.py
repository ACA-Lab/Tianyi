"""Generate videos from the FP8 Wan2.2 release on A100."""

from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan_modelopt import load_pipeline as load_wan


def unpack_shard(reader):
    tensors = {}
    for key in reader.keys():
        if key.endswith((".input_scale", ".weight_scale")):
            continue
        weight = reader.get_tensor(key)
        if weight.dtype == torch.float8_e4m3fn:
            scale = reader.get_tensor(key + "_scale")
            weight = (weight.float() * scale.float()).to(torch.bfloat16)
        tensors[key] = weight
    return tensors


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_wan(config, unpack_shard=unpack_shard)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
