"""Run Lumière with a Q6_K T5 encoder and the advanced FLUX sampler."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_sd import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def load_clip(options):
    from gguf_nodes.dequant import dequantize_tensor, is_quantized
    from gguf_nodes.nodes import DualCLIPLoaderGGUF

    class ClipLoader(DualCLIPLoaderGGUF):
        def load_data(self, paths):
            states = super().load_data(paths)
            for state in states:
                for key, tensor in state.items():
                    if is_quantized(tensor):
                        state[key] = dequantize_tensor(
                            tensor, dtype=torch.float16
                        ).as_subclass(torch.Tensor)
            return states

    return ClipLoader().load_clip(**options)[0]


@torch.inference_mode()
@cpu_generator()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        BasicScheduler,
        KSamplerSelect,
        RandomNoise,
        SamplerCustomAdvanced,
    )
    from comfy_extras.nodes_flux import FluxGuidance
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux

    def options(key):
        return {k: v for k, v in graph[key]["inputs"].items() if k != "model"}

    model = nodes.UNETLoader().load_unet(**options("398"))[0]
    vae = nodes.VAELoader().load_vae(**options("10"))[0]
    clip = load_clip(options("426"))
    model = ModelSamplingFlux().patch(model, **options("364"))[0]
    sigmas = BasicScheduler.execute(model, **options("361"))[0]
    sampler = KSamplerSelect.execute(**options("360"))[0]
    latent = nodes.EmptyLatentImage().generate(**options("5"))[0]
    guidance = options("363")["guidance"]

    for request in requests:
        text = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
        positive = FluxGuidance.execute(text, guidance)[0]
        guider = BasicGuider.execute(model, positive)[0]
        noise = RandomNoise.execute(request["seed"])[0]
        samples = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[
            0
        ]
        pixels = nodes.VAEDecode().decode(vae, samples)[0][0].cpu().numpy()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8)).save(output)


if __name__ == "__main__":
    main("flux_lumiere_alpha", render)
