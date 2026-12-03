"""Generate HunyuanVideo clips with the HeyGen-6 Musubi LoRA."""

from pathlib import Path

import torch
from safetensors import safe_open

from tianyi.models.hunyuan_native import generate_lora_clips


@torch.no_grad()
def fuse_musubi(transformer, adapter):
    with safe_open(adapter, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        for name, module in transformer.named_modules():
            prefix = "lora_unet_" + name.replace(".", "_")
            if prefix + ".alpha" in keys:
                down = weights.get_tensor(prefix + ".lora_down.weight").to(
                    module.weight.device, torch.float32
                )
                up = weights.get_tensor(prefix + ".lora_up.weight").to(
                    module.weight.device, torch.float32
                )
                alpha = weights.get_tensor(prefix + ".alpha").item()
                module.weight.add_(
                    (up @ down).to(module.weight.dtype), alpha=alpha / down.shape[0]
                )


if __name__ == "__main__":
    generate_lora_clips(Path(__file__).with_name("config.json"), __doc__, fuse_musubi)
