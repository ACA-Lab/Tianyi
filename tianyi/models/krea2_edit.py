"""Load the distinct, version-pinned Krea 2 community pipelines and their adapters."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, base=None, device=None):
    torch.set_num_threads(4)
    name = config["adapter_name"]
    if base is None:
        base = snapshot_download(
            **config["base"],
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
        )
    pipe = DiffusionPipeline.from_pretrained(
        base,
        custom_pipeline=f"/opt/tianyi/krea2-edit/{name}/pipeline.py",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(weight.parent), weight_name=weight.name, adapter_name=name
    )
    pipe.set_adapters([name], weights=[1.0])
    if "processor" in config:
        pipe.vl_processor_id = str(download_files(**config["processor"]))
    if device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_model_cpu_offload(device=device)
    return pipe
