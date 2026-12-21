"""Generate images with the Z-Image-Turbo training adapter v2 on MetaX C500."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="dedistill_v2"
    )
    pipe.set_adapters(["dedistill_v2"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
