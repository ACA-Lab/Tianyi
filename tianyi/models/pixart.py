"""Load the PixArt pipeline and scheduler selected for a text-to-image run."""

import torch
from huggingface_hub import snapshot_download


def load_pipeline(config, *, pipeline_class, scheduler_class, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = pipeline_class.from_pretrained(
        snapshot, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    pipe.scheduler = scheduler_class.from_config(config["scheduler"])
    return pipe.to(device)
