"""Generate images with SegMoE SD 4×2 v0 on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import DDPMScheduler, StableDiffusionPipeline
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from segmoe.main import SegMoEPipeline, SparseMoeBlock
from transformers import CLIPTextModel

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/segmoe_sd_4x2_v0/config.json"
UNET_WEIGHTS = "unet/diffusion_pytorch_model.safetensors"


def load_unet(snapshot):
    recipe = SegMoEPipeline.__new__(SegMoEPipeline)
    unet = recipe.create_empty(str(snapshot))
    if recipe.config["type"] != "sd" or not any(
        isinstance(module, SparseMoeBlock) for module in unet.modules()
    ):
        raise ValueError("SegMoE SD sparse UNet topology is missing")

    weights = load_file(snapshot / UNET_WEIGHTS, device="cpu")
    unet.load_state_dict(weights, strict=True)
    for name, loaded in unet.state_dict().items():
        if not torch.equal(loaded, weights[name].to(loaded.dtype)):
            raise ValueError(f"SegMoE UNet weight differs after loading: {name}")
    return unet.half()


def load_component(cls, path):
    component, info = cls.from_pretrained(
        path, torch_dtype=torch.float16, local_files_only=True, output_loading_info=True
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Incomplete checkpoint for {path}: {info}")
    return component


def load_pipeline(config):
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "model_index.json",
                "unet/config.json",
                UNET_WEIGHTS,
                *config["component_files"],
            ],
        )
    )
    unet = load_unet(snapshot)
    vae = load_component(Float32Decoder, snapshot / "vae")
    text_encoder = load_component(CLIPTextModel, snapshot / "text_encoder")
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        torch_dtype=torch.float16,
        local_files_only=True,
        **config["load_options"],
    )
    pipe.vae.float()
    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
