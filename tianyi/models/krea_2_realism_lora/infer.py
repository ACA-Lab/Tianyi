"""Generate a portrait-format image with the Krea 2 Realism LoRA."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.krea2_native import load_base
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_base(config)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="realism"
    )
    pipe.enable_group_offload(
        onload_device=torch.device("cuda:0"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        non_blocking=False,
        use_stream=False,
        exclude_modules=["vae"],
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
