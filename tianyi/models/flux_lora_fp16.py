"""Load a FLUX.1-dev LoRA with the archived FP16 pipeline placement."""

import json
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files


def load_pipeline(
    config, *, device="cuda", fuse=False, text_encoder_2_dtype=None, convert_lora=None
):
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
    if convert_lora is None:
        pipe.load_lora_weights(
            str(adapter), weight_name=adapter.name, adapter_name=name
        )
    else:
        pipe.load_lora_weights(convert_lora(adapter), adapter_name=name)
    if name is not None:
        pipe.set_adapters([name], adapter_weights=[config["adapter_scale"]])
    if fuse:
        pipe.fuse_lora()
    if "scheduler" in config:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    if text_encoder_2_dtype is not None:
        from transformers import T5EncoderModel

        pipe.to(device, torch.float16)
        pipe.text_encoder_2 = T5EncoderModel.from_pretrained(
            weights / "text_encoder_2",
            torch_dtype=text_encoder_2_dtype,
            local_files_only=True,
        ).to(pipe.device)
    elif config.get("cpu_offload"):
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    if config.get("upcast_vae"):
        pipe.vae.float()
    return pipe
