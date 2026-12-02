"""ComfyUI Euler sampler using the diffusion model's frozen Diffusers sigma table."""

import copy
import json
import math
from pathlib import Path

import comfy.sample
import nodes
from diffusers import EulerDiscreteScheduler


class EcomIDEuler(nodes.KSampler):
    def sample(
        self,
        model,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        denoise=1.0,
    ):
        config = json.loads(Path(__file__).with_name("scheduler.json").read_text())
        reference = EulerDiscreteScheduler.from_config(config)
        reference.set_timesteps(steps, device="cpu")
        alpha = reference.alphas_cumprod
        full_sigmas = ((1 - alpha) / alpha).sqrt()
        patched = model.clone()
        sampling = copy.deepcopy(patched.get_model_object("model_sampling"))
        sampling.set_sigmas(full_sigmas)
        patched.add_object_patch("model_sampling", sampling)

        latent = comfy.sample.fix_empty_latent_channels(
            patched,
            latent_image["samples"],
            latent_image.get("downscale_ratio_spacial"),
            latent_image.get("downscale_ratio_temporal"),
        )
        noise = comfy.sample.prepare_noise(
            latent, seed, latent_image.get("batch_index")
        )
        first = float(reference.sigmas[0])
        maximum = float(full_sigmas[-1])
        max_denoise = math.isclose(maximum, first, rel_tol=1e-5) or first > maximum
        native_scale = math.sqrt(1 + first**2) if max_denoise else first
        noise = noise * (float(reference.init_noise_sigma) / native_scale)
        samples = comfy.sample.sample(
            patched,
            noise,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent,
            denoise=denoise,
            noise_mask=latent_image.get("noise_mask"),
            seed=seed,
            sigmas=reference.sigmas.to(patched.load_device),
        )
        result = latent_image.copy()
        result.pop("downscale_ratio_spacial", None)
        result.pop("downscale_ratio_temporal", None)
        result["samples"] = samples
        return (result,)


NODE_CLASS_MAPPINGS = {"EcomIDEuler": EcomIDEuler}
