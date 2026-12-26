"""Generate images with Shakker AWPortrait-QW."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    pipe = QwenImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="indexed"
    )
    pipe.set_adapters(["indexed"], adapter_weights=[1.0])
    if device is None:
        pipe.enable_sequential_cpu_offload()
    else:
        for module in (pipe.vae, pipe.text_encoder, pipe.transformer):
            module.to(device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
