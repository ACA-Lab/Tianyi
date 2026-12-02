"""Load the Wan2.1 denoiser with a LongCat PEFT checkpoint."""

import torch
from diffusers import WanPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = WanPipeline.from_pretrained(
        snapshot_download(**config["base"]), torch_dtype=torch.bfloat16
    )
    state = load_file(hf_hub_download(**config["adapter"]))
    state = {
        "transformer." + key.removeprefix("base_model.model."): tensor
        for key, tensor in state.items()
    }
    pipe.load_lora_weights(state, adapter_name="longcat")
    pipe.set_adapters(["longcat"], adapter_weights=[1.0])
    return pipe
