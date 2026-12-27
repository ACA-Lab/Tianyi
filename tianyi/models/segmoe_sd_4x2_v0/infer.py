"""Generate images with SegMoE SD 4×2 v0."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from segmoe import SegMoEPipeline

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config, *, device="cuda:0"):
    unet_dir = download_component(
        config["checkpoint"],
        "unet",
        ["config.json", "diffusion_pytorch_model.safetensors"],
    )
    # Only use the author's sparse topology builder. The benchmark retained the
    # default tensor layout when loading the combined expert weights.
    experts = SegMoEPipeline.__new__(SegMoEPipeline)
    unet = experts.create_empty(unet_dir.parent)
    unet.load_state_dict(load_file(unet_dir / "diffusion_pytorch_model.safetensors"))
    return load_sd_pipeline(
        config, device=device, upcast_vae=True, unet=unet.to(dtype=torch.float16)
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
