"""Generate images with the Z-Image Distilled Lucis LoRA."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lucis_v3"
    )
    pipe.set_adapters(["lucis_v3"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
