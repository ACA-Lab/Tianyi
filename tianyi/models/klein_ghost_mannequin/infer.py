"""Generate with the FLUX.2 Klein Ghost Mannequin adapter."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    pipe = Flux2KleinPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    if device is None:
        pipe.enable_model_cpu_offload(gpu_id=0)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="ghostmannequin"
    )
    pipe.set_adapters(["ghostmannequin"], adapter_weights=[0.85])
    return pipe if device is None else pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
