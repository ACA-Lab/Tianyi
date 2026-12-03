"""Generate images with Shakker AWPortrait-Z."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    state = load_file(hf_hub_download(**config["adapter"]), device="cpu")
    alpha = {
        key.removesuffix(".lora_A.weight") + ".alpha": torch.tensor(value.shape[0])
        for key, value in state.items()
        if key.endswith(".lora_A.weight")
    }
    state.update(alpha)
    pipe.load_lora_weights(state, adapter_name="awportrait_z")
    pipe.set_adapters(["awportrait_z"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
