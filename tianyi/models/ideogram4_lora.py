"""Apply the released low-rank updates to the selected native Ideogram transformer."""

import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, down, up):
        super().__init__()
        self.base = base
        self.register_buffer("down", down, persistent=False)
        self.register_buffer("up", up, persistent=False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def compute_dtype(self):
        return getattr(self.base, "compute_dtype", None)

    def forward(self, x):
        update = F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
        return self.base(x) + update


def attach_adapter(transformer, adapter, dtype):
    state = load_file(hf_hub_download(**adapter))
    for key, down in state.items():
        if key.endswith(".lora_A.weight"):
            stem = key.removesuffix(".lora_A.weight")
            name = stem.removeprefix("diffusion_model.")
            base = transformer.get_submodule(name)
            up = state[stem + ".lora_B.weight"]
            target_dtype = getattr(base, "compute_dtype", None) or dtype
            wrapper = LoRALinear(
                base,
                down.to(base.weight.device, target_dtype),
                up.to(base.weight.device, target_dtype),
            )
            transformer.set_submodule(name, wrapper)
