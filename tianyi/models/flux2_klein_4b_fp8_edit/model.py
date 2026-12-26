"""Restore the scaled FP8 FLUX.2 weights for the A100 BF16 computation."""

import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open


def load_weights(checkpoint, cast_unquantized):
    state = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        for name in weights.keys():
            if name.endswith((".weight_scale", ".input_scale")):
                continue
            value = weights.get_tensor(name)
            if value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                scale = weights.get_tensor(
                    name.removesuffix(".weight") + ".weight_scale"
                )
                value = (value.float() * scale.float()).to(torch.bfloat16)
            elif cast_unquantized and value.is_floating_point():
                value = value.to(torch.bfloat16)
            state[name] = value
    return state


def load_pipeline(config, *, device=None):
    is_base = config["base_checkpoint"]
    if is_base:
        torch.set_num_threads(8)
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "vae/*",
            "transformer/config.json",
        ],
    )
    state = load_weights(
        hf_hub_download(**config["checkpoint"]), cast_unquantized=is_base
    )
    transformer = Flux2Transformer2DModel.from_single_file(
        state,
        config=base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    del state
    pipe = Flux2KleinPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if is_base:
        pipe.vae.enable_tiling()
    return pipe
