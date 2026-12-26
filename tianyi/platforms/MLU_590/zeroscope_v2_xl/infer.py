"""Run both Zeroscope stages on one MLU590."""

import torch
import torch_mlu  # noqa: F401
from accelerate import cpu_offload_with_hook
from diffusers import TextToVideoSDPipeline

from tianyi.models.zeroscope_v2_xl.infer import main

from .graph import spatial_layers


def prepare(pipe):
    # XL encodes its input video before denoising.
    components = (pipe.text_encoder, pipe.vae, pipe.unet)
    if isinstance(pipe, TextToVideoSDPipeline):
        components = (pipe.text_encoder, pipe.unet, pipe.vae)
    hook = None
    for component in components:
        _, hook = cpu_offload_with_hook(
            component, torch.device("mlu:0"), prev_module_hook=hook
        )
    pipe.final_offload_hook = hook
    pipe.enable_vae_slicing()
    pipe.unet.enable_forward_chunking(chunk_size=1, dim=1)
    layers = spatial_layers(pipe.unet)

    def generate(*args, **kwargs):
        try:
            return pipe(*args, **kwargs)
        finally:
            # The next clip may reload the UNet at different addresses.
            torch.mlu.synchronize()
            for layer in layers:
                layer.clear()

    return generate


if __name__ == "__main__":
    main(prepare, torch.mlu)
