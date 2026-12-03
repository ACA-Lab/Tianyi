"""Generate a FLUX.1 image conditioned on a caption and a Flex Redux reference."""

import gc
import json
from pathlib import Path

import comfy.clip_vision
import comfy.model_management as model_management
import comfy.utils
import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.nodes_custom_sampler import (
    BasicGuider,
    BasicScheduler,
    KSamplerSelect,
    RandomNoise,
    SamplerCustomAdvanced,
)
from comfy_extras.nodes_flux import FluxGuidance
from comfy_extras.nodes_model_advanced import ModelSamplingFlux
from comfy_extras.nodes_sd3 import EmptySD3LatentImage
from PIL import Image

from tianyi.models.comfy_video import download_weight, image_requests


def load_models(specs):
    weights = {}
    for role, spec in specs.items():
        path = Path(download_weight(spec))
        folder_paths.add_model_folder_path(
            spec["folder"], str(path.parent), is_default=True
        )
        weights[role] = path
    model = nodes.UNETLoader().load_unet(weights["flux"].name, "default")[0]
    clip = nodes.DualCLIPLoader().load_clip(
        weights["clip"].name, weights["t5"].name, "flux", "cpu"
    )[0]
    vae = nodes.VAELoader().load_vae(weights["vae"].name)[0]
    config = Path(comfy.clip_vision.__file__).with_name("clip_vision_siglip_512.json")
    vision = comfy.clip_vision.ClipVisionModel(config)
    vision.load_sd(comfy.utils.load_torch_file(str(weights["vision"])))
    redux = nodes.StyleModelLoader().load_style_model(weights["redux"].name)[0]
    return model, clip, vae, vision, redux


def reference_features(path, vision):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image).copy()).float().unsqueeze(0) / 255
    # The 40 GB worker alternated the SigLIP and diffusion weights on CUDA.
    model_management.free_memory(1e30, vision.load_device, [])
    model_management.soft_empty_cache()
    features = nodes.CLIPVisionEncode().encode(vision, pixels, "none")[0]
    model_management.free_memory(1e30, vision.load_device, [])
    model_management.soft_empty_cache()
    return features


def generate(request, model, clip, vae, vision, redux):
    features = reference_features(request["image"], vision)
    conditioning = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
    conditioning = nodes.StyleModelApply().apply_stylemodel(
        conditioning, redux, features, 1.0, "multiply"
    )[0]
    conditioning = FluxGuidance.execute(conditioning, 3.5).result[0]
    patched = ModelSamplingFlux().patch(model, 1.15, 0.5, 1024, 1024)[0]
    latent = EmptySD3LatentImage.execute(1024, 1024, 1).result[0]
    noise = RandomNoise.execute(request["seed"]).result[0]
    guider = BasicGuider.execute(patched, conditioning).result[0]
    sampler = KSamplerSelect.execute("deis").result[0]
    sigmas = BasicScheduler.execute(patched, "beta", 30, 1.0).result[0]
    samples = SamplerCustomAdvanced.execute(
        noise, guider, sampler, sigmas, latent
    ).result[0]
    image = (
        nodes.VAEDecode().decode(vae, samples)[0][0].detach().clamp(0, 1).cpu().numpy()
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * 255).round().astype(np.uint8)).save(output)


def main():
    requests = image_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    components = load_models(config["models"])
    for request in requests:
        generate(request, *components)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
