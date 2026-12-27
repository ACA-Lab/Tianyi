"""Generate a FLUX Krea BLAZE image with a two-stage UniPC schedule."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_flux import (
    comfy_rms_norm,
    load_fp8_model,
)
from tianyi.platforms.Ascend_910B.comfy_sd import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


@torch.inference_mode()
@cpu_generator()
@comfy_rms_norm()
def render(graph, requests):
    import folder_paths
    import nodes
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        BasicScheduler,
        KSamplerSelect,
        RandomNoise,
        SamplerCustomAdvanced,
        SplitSigmas,
    )
    from comfy_extras.nodes_flux import FluxGuidance
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux

    def options(key):
        return {
            k: v for k, v in graph[key]["inputs"].items() if not isinstance(v, list)
        }

    path = folder_paths.get_full_path_or_raise(
        "diffusion_models", options("75")["unet_name"]
    )
    model = load_fp8_model(path, model_options={})
    clip = nodes.DualCLIPLoader().load_clip(**options("11"))[0]
    vae = nodes.VAELoader().load_vae(**options("10"))[0]
    low = ModelSamplingFlux().patch(model, **options("37"))[0]
    high = ModelSamplingFlux().patch(model, **options("53"))[0]
    sampler = KSamplerSelect.execute(**options("16"))[0]
    latent = nodes.EmptyLatentImage().generate(**options("5"))[0]
    schedule = BasicScheduler.execute(low, **options("17"))[0]
    first, second = SplitSigmas.execute(schedule, options("45")["step"])

    def stage(denoiser, positive, noise, sigmas, samples):
        guider = BasicGuider.execute(denoiser, positive)[0]
        denoised = SamplerCustomAdvanced.execute(
            noise, guider, sampler, sigmas, samples
        )[1]
        return nodes.VAEDecode().decode(vae, denoised)[0]

    for request in requests:
        seed = request["seed"]
        noise = RandomNoise.execute(seed)[0]
        text = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
        positive = FluxGuidance.execute(text, options("38")["guidance"])[0]
        small = stage(low, positive, noise, first, latent)
        large = nodes.ImageScaleBy().upscale(small, **options("79"))[0]
        encoded = nodes.VAEEncode().encode(vae, large)[0].copy()
        # InjectLatentNoise+ restarts the CPU generator at the prompt seed.
        x = encoded["samples"]
        jitter = torch.randn(
            x.shape, generator=torch.manual_seed(seed), device="cpu", dtype=x.dtype
        )
        encoded["samples"] = x + jitter * options("50")["noise_strength"]
        pixels = stage(high, positive, noise, second, encoded)[0].cpu().numpy()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8)).save(output)


if __name__ == "__main__":
    main("flux_krea_blaze", render)
