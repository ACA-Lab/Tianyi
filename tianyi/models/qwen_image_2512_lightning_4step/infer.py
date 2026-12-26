"""Generate images with Qwen-Image-2512 Lightning 4-step."""

from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImagePipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None, prepare=None):
    torch.set_num_threads(4)
    base = download_files(**config["base"])
    pipe = QwenImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lightning"
    )
    pipe.set_adapters(["lightning"], adapter_weights=[1.0])
    if prepare is not None:
        prepare(pipe)
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
