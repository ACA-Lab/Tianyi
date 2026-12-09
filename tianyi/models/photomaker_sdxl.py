"""Load the shared SDXL base and a PhotoMaker identity adapter."""

import json
from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from photomaker import PhotoMakerStableDiffusionXLPipeline

from tianyi.models.modelscope_files import download_files


def load_pipeline(adapter, version, *, device=None):
    source = json.loads(Path(__file__).with_suffix(".json").read_text())
    base = download_files(**source)
    weights = Path(hf_hub_download(**adapter))
    pipe = PhotoMakerStableDiffusionXLPipeline.from_pretrained(
        base, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.load_photomaker_adapter(
        str(weights.parent),
        subfolder="",
        weight_name=weights.name,
        trigger_word="img",
        pm_version=version,
    )
    pipe.fuse_lora()
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    options = {} if device is None else {"device": device}
    pipe.enable_model_cpu_offload(**options)
    pipe.id_encoder.to(device or "cuda", dtype=torch.float16)
    return pipe
