"""Load an FP16 T2I adapter with the SDXL base's scheduler and VAE."""

import torch
from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter


def load_pipeline(config, *, adapter_variant="fp16", device="cuda:0"):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    adapter = T2IAdapter.from_pretrained(
        **config["adapter"], variant=adapter_variant, **options
    )
    return StableDiffusionXLAdapterPipeline.from_pretrained(
        **config["base"], adapter=adapter, **options
    ).to(device)
