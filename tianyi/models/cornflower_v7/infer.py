"""Generate images with Cornflower v7."""

from pathlib import Path

import torch
from diffusers import KDPM2AncestralDiscreteScheduler
from diffusers.models.attention_processor import Attention
from huggingface_hub import hf_hub_download
from torch import nn

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


class Hypernetwork(nn.Module):
    def __init__(self, width, weights):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(width, width * 2), nn.Linear(width * 2, width)
        )
        self.load_state_dict(weights)

    def forward(self, context):
        return context + self.linear(context)


class ContextProjection(nn.Module):
    def __init__(self, projection, hypernetwork):
        super().__init__()
        self.projection = projection
        self.hypernetwork = hypernetwork

    def forward(self, context):
        adjusted = self.hypernetwork(context.float()).to(context.dtype)
        return self.projection(adjusted)


def _load_hypernetwork(unet, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    networks = {
        width: tuple(
            Hypernetwork(width, weights)
            .to(device=unet.device, dtype=torch.float32)
            .eval()
            for weights in pair
        )
        for width, pair in state.items()
        if isinstance(width, int)
    }
    for layer in unet.modules():
        if isinstance(layer, Attention) and layer.to_k.in_features in networks:
            key, value = networks[layer.to_k.in_features]
            layer.to_k = ContextProjection(layer.to_k, key)
            layer.to_v = ContextProjection(layer.to_v, value)


def load_pipeline(
    config, *, device="cuda:0", scheduler_class=KDPM2AncestralDiscreteScheduler
):
    pipe = load_single_file(config, device=device)
    pipe.scheduler = scheduler_class.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    repo = config["checkpoint"]
    for filename in config["embeddings"]:
        path = hf_hub_download(
            repo["repo_id"], revision=repo["revision"], filename=filename
        )
        pipe.load_textual_inversion(
            path, token=Path(filename).stem, local_files_only=True
        )
    path = hf_hub_download(
        repo["repo_id"], revision=repo["revision"], filename=config["hypernetwork"]
    )
    _load_hypernetwork(pipe.unet, path)
    return pipe


def generate(pipe, prompt, *, seed, generator_device, eta_noise_seed_delta, **sampling):
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // pipe.vae_scale_factor,
        sampling["width"] // pipe.vae_scale_factor,
    )
    with torch.inference_mode():
        initial = torch.Generator(generator_device).manual_seed(seed)
        latents = torch.randn(
            shape, device=generator_device, dtype=pipe.unet.dtype, generator=initial
        )
        ancestral = torch.Generator(generator_device).manual_seed(
            seed + eta_noise_seed_delta
        )
        return pipe(prompt, latents=latents, generator=ancestral, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
