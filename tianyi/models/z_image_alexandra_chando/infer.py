"""Generate images with Z-Image Alexandra Chando LoRA."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, offload_device=None):
    source = snapshot_download(**config["base"])
    pipe = ZImagePipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(weight.parent),
        weight_name=weight.name,
        adapter_name="alexandra_chando",
        local_files_only=True,
    )
    pipe.set_adapters(["alexandra_chando"], adapter_weights=[1.0])
    if offload_device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_model_cpu_offload(gpu_id=0, device=offload_device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
