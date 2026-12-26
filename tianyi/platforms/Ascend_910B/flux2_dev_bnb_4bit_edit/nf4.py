"""Load the non-nested NF4 weights in the FLUX.2 dev checkpoint."""

import json
import re

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import Flux2Transformer2DModel
from safetensors import safe_open
from transformers import AutoConfig, Mistral3ForConditionalGeneration


def expand(raw, state, absmax, code):
    if (state["quant_type"], state["blocksize"], state["dtype"]) != (
        "nf4",
        64,
        "bfloat16",
    ):
        raise ValueError("Expected BF16 weights packed in 64-value NF4 blocks")
    blocks = raw.reshape(-1, 32)
    byte = torch.arange(256)
    pairs = torch.stack((code[byte >> 4], code[byte & 15]), dim=1)
    weights = torch.empty(len(blocks), 64, dtype=torch.bfloat16)
    for start in range(0, len(blocks), 65536):
        chunk = slice(start, start + 65536)
        weights[chunk] = pairs[blocks[chunk].long()].view(-1, 64) * absmax[chunk, None]
    return weights.reshape(state["shape"])


def load_module(module, directory):
    index = next(directory.glob("*.safetensors.index.json"))
    shards = json.loads(index.read_text())["weight_map"]
    remaining = set(module.state_dict())
    mapping = getattr(module, "_checkpoint_conversion_mapping", {})
    for shard in sorted(set(shards.values())):
        with safe_open(directory / shard, framework="pt") as tensors:
            # A scale or codebook can be in a different shard from its weights.
            def read(name):
                if shards[name] == shard:
                    return tensors.get_tensor(name)
                with safe_open(directory / shards[name], framework="pt") as other:
                    return other.get_tensor(name)

            for name in tensors.keys():
                if name.endswith(
                    (".absmax", ".quant_map", ".quant_state.bitsandbytes__nf4")
                ):
                    continue
                key = name
                for pattern, replacement in mapping.items():
                    key = re.sub(pattern, replacement, key)
                remaining.remove(key)
                value = read(name)
                if value.dtype == torch.uint8:
                    state = read(name + ".quant_state.bitsandbytes__nf4")
                    value = expand(
                        value,
                        json.loads(bytes(state.tolist())),
                        read(name + ".absmax"),
                        read(name + ".quant_map"),
                    )
                set_module_tensor_to_device(
                    module, key, "cpu", value=value, dtype=torch.bfloat16
                )
    if remaining:
        raise ValueError(f"Missing {directory.name} weights: {sorted(remaining)}")
    return module.eval()


def components(path):
    config = AutoConfig.from_pretrained(path / "text_encoder")
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    transformer = json.loads((path / "transformer/config.json").read_text())
    transformer.pop("quantization_config", None)
    with init_empty_weights():
        text = Mistral3ForConditionalGeneration(config)
        model = Flux2Transformer2DModel.from_config(transformer)
    return {
        "text_encoder": load_module(text, path / "text_encoder"),
        "transformer": load_module(model, path / "transformer"),
    }
