"""Keep the FLUX denoiser and VAE on the first GPU and the text encoders on the second."""

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder


class TwoGPUFluxPipeline(FluxPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options)
    pipe = TwoGPUFluxPipeline.from_pretrained(source, vae=vae, **options)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    pipe.transformer.to("cuda:0")
    vae.to("cuda:0", dtype=torch.float32)
    vae.enable_slicing()
    vae.enable_tiling()
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        encoder.to("cuda:1")
        add_hook_to_module(
            encoder, AlignDevicesHook(execution_device="cuda:1", io_same_device=True)
        )
    return pipe
