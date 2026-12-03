"""Load Z-Image LoRA tensors whose implicit alpha equals the down-projection rank."""

import torch
from safetensors.torch import load_file


def load_rank_scaled_lora(pipe, filename, name):
    state = load_file(filename, device="cpu")
    alpha = {
        key.removesuffix(".lora_A.weight") + ".alpha": torch.tensor(value.shape[0])
        for key, value in state.items()
        if key.endswith(".lora_A.weight")
    }
    state.update(alpha)
    pipe.load_lora_weights(state, adapter_name=name)
    pipe.set_adapters([name], adapter_weights=[1.0])
