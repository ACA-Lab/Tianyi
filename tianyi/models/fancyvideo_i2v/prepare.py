"""Prepare SD 1.5 for FancyVideo's 3D U-Net and Diffusers 0.11 VAE."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def prepare_models(config, root):
    fancy = Path(snapshot_download(**config["checkpoint"])) / "resources/models"
    for component in fancy.iterdir():
        (root / component.name).symlink_to(component)
    base = Path(snapshot_download(**config["base"]))
    sd15 = root / "stable-diffusion-v1-5"
    parameters = json.loads(Path(__file__).with_name("sd15.json").read_text())
    for name, values in parameters.items():
        dest = sd15 / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(values))
    for name in ("vocab.json", "merges.txt"):
        (sd15 / "tokenizer" / name).symlink_to(base / "tokenizer" / name)

    unet = load_file(str(base / "unet/diffusion_pytorch_model.fp16.safetensors"))
    torch.save(unet, sd15 / "unet/diffusion_pytorch_model.bin")
    del unet
    vae = load_file(str(base / "vae/diffusion_pytorch_model.fp16.safetensors"))
    keys = {
        ".to_q.": ".query.",
        ".to_k.": ".key.",
        ".to_v.": ".value.",
        ".to_out.0.": ".proj_attn.",
    }
    weights = {}
    for name, tensor in vae.items():
        if ".mid_block.attentions.0." in name:
            for old, new in keys.items():
                name = name.replace(old, new)
        weights[name] = tensor
    save_file(weights, str(sd15 / "vae/diffusion_pytorch_model.safetensors"))

    # The archived text encoder rounded the OpenAI weights to bfloat16 before FP16 export.
    clip = Path(snapshot_download(**config["clip"])) / "model.safetensors"
    with safe_open(str(clip), framework="pt", device="cpu") as source:
        text = {
            name: source.get_tensor(name).bfloat16().half()
            for name in source.keys()
            if name.startswith("text_model.")
            and name != "text_model.embeddings.position_ids"
        }
    save_file(
        text, str(sd15 / "text_encoder/model.safetensors"), metadata={"format": "pt"}
    )
