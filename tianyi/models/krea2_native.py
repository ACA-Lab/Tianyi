"""Load the original single-file Krea 2 weights with Diffusers' native modules."""

import re

import torch
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    Krea2Pipeline,
    Krea2Transformer2DModel,
)
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3VLModel

ROOT_NAMES = {
    "first": "img_in",
    "tmlp.0": "time_embed.linear_1",
    "tmlp.2": "time_embed.linear_2",
    "tproj.1": "time_mod_proj",
    "txtmlp.0": "txt_in.norm",
    "txtmlp.1": "txt_in.linear_1",
    "txtmlp.3": "txt_in.linear_2",
    "last": "final_layer",
    "txtfusion": "text_fusion",
    "blocks": "transformer_blocks",
}
BLOCK_NAMES = {
    ".prenorm.scale": ".norm1.weight",
    ".postnorm.scale": ".norm2.weight",
    ".attn.qknorm.qnorm.scale": ".attn.norm_q.weight",
    ".attn.qknorm.knorm.scale": ".attn.norm_k.weight",
    ".attn.wq.": ".attn.to_q.",
    ".attn.wk.": ".attn.to_k.",
    ".attn.wv.": ".attn.to_v.",
    ".attn.wo.": ".attn.to_out.0.",
    ".attn.gate.": ".attn.to_gate.",
    ".mlp.": ".ff.",
}


def parameter_name(source):
    for prefix, name in ROOT_NAMES.items():
        if source.startswith(prefix + "."):
            key = name + source[len(prefix) :]
            break
    else:
        raise ValueError(f"Unknown Krea parameter {source}")
    if re.fullmatch(r"transformer_blocks\.\d+\.mod\.lin", key):
        return key.removesuffix("mod.lin") + "scale_shift_table"
    if key == "final_layer.modulation.lin":
        return "final_layer.scale_shift_table"
    for old, new in BLOCK_NAMES.items():
        key = key.replace(old, new)
    if key.endswith(".scale"):
        return key.removesuffix(".scale") + ".weight"
    return key


def load_base(config, pipeline_class=Krea2Pipeline, *, checkpoint_path=None):
    dtype = getattr(torch, config["dtype"])
    with torch.device("meta"):
        transformer = Krea2Transformer2DModel()
    if checkpoint_path is None:
        checkpoint_path = hf_hub_download(**config["checkpoint"])
    with safe_open(checkpoint_path, framework="pt", device="cpu") as weights:
        state = {}
        for source in weights.keys():
            name = parameter_name(source)
            tensor = weights.get_tensor(source)
            if re.fullmatch(r"transformer_blocks\.\d+\.scale_shift_table", name):
                tensor = tensor.reshape(6, -1)
            state[name] = tensor.to(dtype=dtype)
        transformer.load_state_dict(state, strict=True, assign=True)

    text = snapshot_download(**config["encoder"])
    tokenizer = AutoTokenizer.from_pretrained(text)
    encoder = Qwen3VLModel.from_pretrained(text, torch_dtype=dtype)
    vae = AutoencoderKLQwenImage.from_pretrained(
        snapshot_download(**config["vae"]), subfolder="vae", torch_dtype=dtype
    )
    if "vae_dtype" in config:
        vae.to(dtype=getattr(torch, config["vae_dtype"]))
        vae.register_to_config(force_upcast=False)
    scheduler = FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=6400,
    )
    return pipeline_class(
        scheduler=scheduler,
        vae=vae,
        text_encoder=encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        is_distilled=config["distilled"],
    )
