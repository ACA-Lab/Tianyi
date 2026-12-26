"""Generate X-mix V2.0 illustrations with DPM++ SDE Karras."""

from functools import partial
from pathlib import Path

import torch
from diffusers import LMSDiscreteScheduler
from k_diffusion.external import DiscreteEpsDDPMDenoiser
from k_diffusion.sampling import (
    BrownianTreeNoiseSampler,
    get_sigmas_karras,
    sample_dpmpp_sde,
)
from torch.nn.functional import interpolate

from tianyi.models.sd15_author import conditioning, load_pipeline
from tianyi.models.text_to_image import run_cli


def brownian_increments(tree, schedule):
    # Compute both SDE intervals on the CPU so device log/exp rounding cannot change the tree.
    for start, end in zip(schedule[:-2], schedule[1:-1]):
        t, next_t = -start.log(), -end.log()
        midpoint = t + (next_t - t) / 2
        yield tree((-t).exp(), (-midpoint).exp())
        yield tree((-t).exp(), (-next_t).exp())


def sample(model, latents, *, seed, steps, strength, eta):
    sigmas = get_sigmas_karras(
        int(steps / strength), model.sigma_min.item(), model.sigma_max.item()
    )
    # WebUI seeds the SDE tree directly. ENSD only offsets its separate randn_like queue.
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(seed))
    tree = BrownianTreeNoiseSampler(noise, sigmas[-2], sigmas[0], seed=[seed])

    schedule = sigmas[-(steps + 1) :]
    increments = brownian_increments(tree, schedule)

    def brownian(_start, _end):
        return next(increments).to(latents.device)

    return sample_dpmpp_sde(
        model,
        latents + (noise * schedule[0]).to(latents.device),
        schedule.to(latents.device),
        eta=eta,
        noise_sampler=brownian,
        disable=True,
    )


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    width,
    height,
    negative_prompt,
    num_inference_steps,
    guidance_scale,
    clip_skip,
    eta,
    upscale,
    denoising_strength,
):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    context = torch.cat([inputs["negative_prompt_embeds"], inputs["prompt_embeds"]])

    def predict(latents, timestep):
        batch = torch.cat([latents, latents]).to(pipe.unet.dtype)
        prediction = pipe.unet(batch, timestep, encoder_hidden_states=context).sample
        uncond, cond = prediction.float().chunk(2)
        return uncond + guidance_scale * (cond - uncond)

    model = DiscreteEpsDDPMDenoiser(
        predict, pipe.scheduler.alphas_cumprod, quantize=False
    ).to(pipe.device)
    denoise = partial(sample, model, seed=seed, steps=num_inference_steps, eta=eta)
    shape = (1, pipe.unet.config.in_channels, height // 8, width // 8)
    latents = denoise(torch.zeros(shape, device=pipe.device), strength=1)
    enlarged = interpolate(
        latents.cpu(), scale_factor=upscale, mode="bicubic", antialias=True
    )
    latents = denoise(enlarged.to(pipe.device), strength=denoising_strength)
    scaled = latents / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(scaled.to(pipe.vae.dtype)).sample
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


def main(*, device="cuda:0"):
    def load(config):
        pipe = load_pipeline(
            config, device=device, scheduler_class=LMSDiscreteScheduler
        )
        # The last VAE residual block can overflow in FP16 at 1024 × 1024.
        pipe.vae.float()
        return pipe

    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)


if __name__ == "__main__":
    main()
