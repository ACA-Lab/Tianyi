"""Generate videos from the NVFP4 Wan2.2 release on A100."""

from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan_modelopt import load_pipeline as load_wan

E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32
)


def unpack_weight(packed, block_scale, tensor_scale):
    rows, columns = packed.shape
    output = torch.empty((rows, 2 * columns), dtype=torch.bfloat16)
    multiplier = tensor_scale.float().item()
    for first in range(0, rows, 256):
        chunk = packed[first : first + 256]
        codes = torch.stack((chunk & 15, chunk >> 4), dim=-1)
        blocks = E2M1[codes.long()].reshape(len(chunk), -1, 16)
        scale = block_scale[first : first + 256].float() * multiplier
        output[first : first + 256] = (blocks * scale.unsqueeze(-1)).flatten(1)
    return output


def unpack_shard(reader):
    tensors = {}
    for key in reader.keys():
        if key.endswith((".input_scale", ".weight_scale", ".weight_scale_2")):
            continue
        weight = reader.get_tensor(key)
        if key.endswith(".weight") and weight.dtype == torch.uint8:
            weight = unpack_weight(
                weight,
                reader.get_tensor(key + "_scale"),
                reader.get_tensor(key + "_scale_2"),
            )
        tensors[key] = weight
    return tensors


def load_pipeline(config):
    return load_wan(config, unpack_shard=unpack_shard)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
