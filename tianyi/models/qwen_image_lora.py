"""Apply one or more named LoRAs to the Qwen-Image pipeline."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files


def _with_adapters(pipeline_class, base, adapters, weights):
    pipe = pipeline_class.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    for name, source in adapters.items():
        adapter = Path(hf_hub_download(**source))
        pipe.load_lora_weights(
            str(adapter.parent), weight_name=adapter.name, adapter_name=name
        )
    pipe.set_adapters(list(adapters), adapter_weights=weights)
    return pipe


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    return _with_adapters(
        pipeline_class,
        snapshot_download(**config["base"]),
        config["adapters"],
        config["weights"],
    )


def create_wuli_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    return _with_adapters(
        pipeline_class,
        download_files(**config["base"]),
        {"turbo": config["adapter"]},
        [1.0],
    )


def load_wuli_pipeline(config):
    pipe = create_wuli_pipeline(config, QwenImagePipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImagePipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe
