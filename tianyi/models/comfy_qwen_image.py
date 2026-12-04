"""Load Diffusers Qwen-Image component files into their native ComfyUI models."""

import json
from pathlib import Path

import comfy.sd
import torch
from safetensors.torch import load_file


def load_shards(directory, index_file):
    index = json.loads((directory / index_file).read_text())
    state = {}
    for filename in sorted(set(index["weight_map"].values())):
        state.update(load_file(directory / filename))
    return state


def load_text_encoder(directory):
    state = load_shards(directory, "model.safetensors.index.json")
    return comfy.sd.load_text_encoder_state_dicts(
        [state],
        clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
        model_options={"dtype": torch.bfloat16},
        disable_dynamic=True,
    )


def load_vae(directory):
    state = load_file(directory / "diffusion_pytorch_model.safetensors")
    names = json.loads(Path(__file__).with_name("comfy_qwen_vae_keys.json").read_text())
    return comfy.sd.VAE(sd={names[key]: value for key, value in state.items()})
