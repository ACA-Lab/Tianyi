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


def load_chroma_pipeline(config, *, device="cuda"):
    pipe = TwoGPUChromaPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    if config.get("cast_all_components"):
        # T5 can retain FP32 projections even when loaded with torch_dtype=float16.
        pipe.to(dtype=torch.float16)
    return place_pipeline(
        pipe,
        ((pipe.text_encoder, f"{device}:1"),),
        config["scheduler"],
        device=f"{device}:0",
    )


def place_pipeline(pipe, encoders, scheduler, *, device="cuda:0"):
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**scheduler)
    pipe.transformer.to(device)
    pipe.vae.to(device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    for encoder, encoder_device in encoders:
        encoder.to(encoder_device)
        add_hook_to_module(
            encoder,
            AlignDevicesHook(execution_device=encoder_device, io_same_device=True),
        )
    return pipe
