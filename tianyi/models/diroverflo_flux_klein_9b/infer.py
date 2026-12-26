"""Run the publisher’s FLUX.2 Klein 9B LoRA with a text prompt."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    pipe = Flux2KleinPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter), weight_name=adapter.name)
    if device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
