"""Load a FLUX.1-dev LoRA with the archived FP16 pipeline placement."""

import json
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, convert_adapter=None, device="cuda"):
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    weights = download_files(**bases["flux_1_dev"]["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    components = {}
    if config.get("upcast_vae"):
        components["vae"] = Float32Decoder.from_pretrained(
            weights, subfolder="vae", **options
        )
    pipe = FluxPipeline.from_pretrained(weights, **components, **options)
    adapter = Path(hf_hub_download(**config["lora"]))
    name = config.get("adapter_name")
    if convert_adapter is None:
        pipe.load_lora_weights(
            str(adapter), weight_name=adapter.name, adapter_name=name
        )
    else:
        pipe.load_lora_weights(convert_adapter(adapter), adapter_name=name)
    if name is not None:
        pipe.set_adapters([name], adapter_weights=[config["adapter_scale"]])
    if "scheduler" in config:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    if device == "cuda" and config.get("cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if config.get("upcast_vae"):
        pipe.vae.float()
    return pipe
