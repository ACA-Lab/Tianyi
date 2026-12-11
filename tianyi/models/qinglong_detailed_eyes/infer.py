"""Generate images with the Qinglong Detailed Eyes LoRA on Z-Image-Turbo."""

import json
from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    torch.set_num_threads(4)
    base = Path(snapshot_download(**config["base"]))
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    state = load_file(hf_hub_download(**config["lora"]))
    index = json.loads(
        (
            base / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )
    names = {
        name[:-7].replace(".", "_"): name[:-7]
        for name in index["weight_map"]
        if name.endswith(".weight")
    }
    adapter = {}
    for name, down in state.items():
        if name.endswith(".lora_down.weight"):
            prefix = name.removesuffix(".lora_down.weight")
            module = "transformer." + names[prefix.removeprefix("lora_unet_")]
            alpha = state[prefix + ".alpha"].item()
            adapter[module + ".lora_A.weight"] = down * (alpha / down.shape[0])
            adapter[module + ".lora_B.weight"] = state[prefix + ".lora_up.weight"]
    pipe.load_lora_weights(adapter, adapter_name="detailed_eyes")
    pipe.set_adapters(["detailed_eyes"], adapter_weights=[0.8])
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
