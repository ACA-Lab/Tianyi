"""Sample clips with the rank-64 HunyuanVideo Cartoon LoRA."""

from pathlib import Path

import torch
from safetensors import safe_open

from tianyi.models.hunyuan_native import generate_lora_clips


@torch.no_grad()
def fuse_cartoon(transformer, adapter):
    with safe_open(adapter, framework="pt", device="cpu") as state:
        for key in state.keys():
            if key.endswith(".lora_A.weight"):
                name = key.removeprefix("diffusion_model.").removesuffix(
                    ".lora_A.weight"
                )
                weight = transformer.get_submodule(name).weight
                down = state.get_tensor(key).to(weight.device, torch.float32)
                up = state.get_tensor(key.replace(".lora_A.", ".lora_B.")).to(
                    weight.device, torch.float32
                )
                weight.add_((up @ down).to(weight.dtype))


if __name__ == "__main__":
    generate_lora_clips(Path(__file__).with_name("config.json"), __doc__, fuse_cartoon)
