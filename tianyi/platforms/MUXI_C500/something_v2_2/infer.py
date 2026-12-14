"""Generate SomethingV2.2 illustrations with two DPM++ 2M Karras passes."""

import json
from pathlib import Path

import torch
from k_diffusion.external import DiscreteEpsDDPMDenoiser
from k_diffusion.sampling import get_sigmas_karras, sample_dpmpp_2m
from torch.nn.functional import interpolate

from tianyi.models.something_v2_2 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.models.textual_inversion import load_embedding


def load_pipeline(config):
    base = Path(infer.__file__).with_name("config.json")
    pipe = infer.load_pipeline(json.loads(base.read_text()))
    load_embedding(pipe, config["embedding"], config["sampling"]["negative_prompt"])
    pipe.vae.float()

    def epsilon(x, t, cond):
        return pipe.unet(x.to(pipe.unet.dtype), t, encoder_hidden_states=cond).sample

    denoiser = DiscreteEpsDDPMDenoiser(
        epsilon, pipe.scheduler.alphas_cumprod, quantize=False
    )
    device = pipe.unet.device

    def schedule(steps):
        return get_sigmas_karras(
            steps, denoiser.sigma_min.item(), denoiser.sigma_max.item()
        )

    steps = config["hires_steps"]
    total = int(steps / config["denoising_strength"])
    low = schedule(config["base_steps"])
    high = schedule(total)[total - steps :]
    return pipe, denoiser.to(device), low.to(device), high.to(device)


def encode(pipe, prompt, negative_prompt):
    # WebUI Clip Skip 2 normalizes the penultimate layer on both branches.
    prompts = pipe.maybe_convert_prompt([prompt, negative_prompt], pipe.tokenizer)
    tokens = pipe.tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=False,
        return_tensors="pt",
    )
    encoder = pipe.text_encoder
    hidden = encoder(
        tokens.input_ids.to(encoder.device), output_hidden_states=True
    ).hidden_states
    return encoder.text_model.final_layer_norm(hidden[-2])


@torch.inference_mode()
def generate(
    model, prompt, *, seed, width, height, hires_scale, guidance_scale, negative_prompt
):
    pipe, denoise, low, high = model
    context = encode(pipe, prompt, negative_prompt)
    base = (height // 8, width // 8)
    hires = tuple(int(n * 8 * hires_scale) // 8 for n in base)

    def guided(x, sigma):
        positive, negative = denoise(
            torch.cat((x, x)), sigma.repeat(2), cond=context
        ).chunk(2)
        return negative + (positive - negative) * guidance_scale

    def noise(size):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn((1, 4, *size), generator=generator, dtype=torch.float16).to(
            pipe.unet.device
        )

    x = sample_dpmpp_2m(guided, noise(base) * low[0], low, disable=True)
    x = interpolate(x, size=hires, mode="nearest-exact")
    x = sample_dpmpp_2m(guided, x + noise(hires) * high[0], high, disable=True)
    latents = x.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents, return_dict=False)[0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
