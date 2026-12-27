"""Restore the double-quantized NF4 scales on CPU before expanding each weight."""

import json

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLQwenImage, QwenImageTransformer2DModel
from safetensors.torch import load_file
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from tianyi.platforms.Ascend_910B.nf4 import expand

QUANT_STATE = ".quant_state.bitsandbytes__nf4"


def decode(tensors, key):
    state = json.loads(bytes(tensors[key + QUANT_STATE].tolist()))
    indices = tensors[key + ".absmax"].flatten()
    scales = tensors[key + ".nested_absmax"].flatten()
    code = tensors[key + ".nested_quant_map"].flatten()
    blocks = scales.repeat_interleave(state["nested_blocksize"])[: indices.numel()]
    absmax = code[indices.long()] * blocks + state["nested_offset"]
    return expand(tensors[key], state, absmax, tensors[key + ".quant_map"].flatten())


def text_key(key):
    if key.startswith("visual."):
        return "model." + key
    if key.startswith("model."):
        return "model.language_model." + key.removeprefix("model.")
    return key


def load_component(path):
    config = json.loads((path / "config.json").read_text())
    config.pop("quantization_config", None)
    if path.name == "vae":
        model = AutoencoderKLQwenImage.from_config(config)
        state = load_file(path / "diffusion_pytorch_model.safetensors")
    else:
        with init_empty_weights(include_buffers=False):
            if path.name == "text_encoder":
                config.get("text_config", {}).pop("quantization_config", None)
                model = Qwen2_5_VLForConditionalGeneration(
                    Qwen2_5_VLConfig.from_dict(config)
                )
            else:
                model = QwenImageTransformer2DModel.from_config(config)
        (index,) = path.glob("*.safetensors.index.json")
        shards = json.loads(index.read_text())["weight_map"]
        state = {}
        for shard in sorted(set(shards.values())):
            tensors = load_file(path / shard)
            for key, value in tensors.items():
                if not key.endswith((".weight", ".bias")):
                    continue
                if key + QUANT_STATE in tensors:
                    value = decode(tensors, key)
                name = text_key(key) if path.name == "text_encoder" else key
                state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
    if any(p.dtype != torch.bfloat16 or p.is_meta for p in model.parameters()):
        raise ValueError(f"Expected BF16 parameters in {path.name}")
    return model.eval()
