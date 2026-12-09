"""Keep the FLUX denoiser and VAE on the first GPU and the text encoders on the other GPUs."""

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import ChromaPipeline, FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder


class MultiGPUFluxPipeline(FluxPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


class TwoGPUChromaPipeline(ChromaPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    return load_pipeline_from_path(snapshot_download(**config["checkpoint"]), config)


def load_pipeline_from_path(source, config):
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options)
    pipe = MultiGPUFluxPipeline.from_pretrained(source, vae=vae, **options)
    vae.float()
    return place_pipeline(
        pipe,
        (
            (pipe.text_encoder, config.get("text_encoder_device", "cuda:1")),
            (pipe.text_encoder_2, config.get("text_encoder_2_device", "cuda:1")),
        ),
        config["scheduler"],
    )


def load_chroma_pipeline(config):
    pipe = TwoGPUChromaPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return place_pipeline(pipe, ((pipe.text_encoder, "cuda:1"),), config["scheduler"])


def place_pipeline(pipe, encoders, scheduler):
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**scheduler)
    pipe.transformer.to("cuda:0")
    pipe.vae.to("cuda:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    for encoder, device in encoders:
        encoder.to(device)
        add_hook_to_module(
            encoder, AlignDevicesHook(execution_device=device, io_same_device=True)
        )
    return pipe
