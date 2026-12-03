"""Generate images with the UltraFlux-v1 transformer and autoencoder."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from ultraflux.autoencoder_kl import AutoencoderKL
from ultraflux.pipeline_flux import FluxPipeline
from ultraflux.transformer_flux import FluxTransformer2DModel

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    source = snapshot_download(**config["checkpoint"])
    options = {
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
        "use_safetensors": True,
    }
    vae = AutoencoderKL.from_pretrained(source, subfolder="vae", **options)
    transformer = FluxTransformer2DModel.from_pretrained(
        source, subfolder="transformer", **options
    )
    pipe = FluxPipeline.from_pretrained(
        source, vae=vae, transformer=transformer, **options
    )
    pipe.scheduler.config.use_dynamic_shifting = False
    pipe.scheduler.config.time_shift = 4
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
