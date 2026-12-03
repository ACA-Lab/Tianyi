"""Keep the FLUX denoiser and VAE on the first GPU and the text encoders on the second."""

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import ChromaPipeline, FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder


class TwoGPUFluxPipeline(FluxPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


class TwoGPUChromaPipeline(ChromaPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options)
    pipe = TwoGPUFluxPipeline.from_pretrained(source, vae=vae, **options)
    vae.float()
    return place_pipeline(
        pipe, (pipe.text_encoder, pipe.text_encoder_2), config["scheduler"]
    )


def load_chroma_pipeline(config):
    pipe = TwoGPUChromaPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return place_pipeline(pipe, (pipe.text_encoder,), config["scheduler"])


def place_pipeline(pipe, encoders, scheduler):
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**scheduler)
    pipe.transformer.to("cuda:0")
    pipe.vae.to("cuda:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    for encoder in encoders:
        encoder.to("cuda:1")
        add_hook_to_module(
            encoder, AlignDevicesHook(execution_device="cuda:1", io_same_device=True)
        )
    return pipe
