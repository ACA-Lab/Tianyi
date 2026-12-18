"""Generate Replicant images in two passes with DPM++ 2M Karras on MetaX C500."""

import json
from pathlib import Path
from types import MethodType

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from k_diffusion.external import DiscreteVDDPMDenoiser
from k_diffusion.sampling import get_sigmas_karras, sample_dpmpp_2m
from torch.nn.functional import interpolate
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.modelscope_files import download_files
from tianyi.models.replicant_v1_0 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.models.textual_inversion import load_embedding


def load_model(config):
    base = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    checkpoint = base["checkpoint"]
    pipe = StableDiffusionPipeline.from_single_file(
        hf_hub_download(**checkpoint),
        config=str(download_files(**base["pipeline_config"])),
        local_files_only=True,
        torch_dtype=torch.float16,
    )
    # Only the training alphas are used by the velocity denoiser.
    pipe.scheduler = PNDMScheduler.from_config(
        base["scheduler"], prediction_type="v_prediction"
    )
    pipe.to("cuda:0")
    embedding = {**checkpoint, "filename": "re-badprompt.safetensors"}
    load_embedding(pipe, embedding, "re-badprompt")

    # The fused CLIP attention on C500 ignores the causal mask.
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)

    def velocity(x, t, cond):
        return pipe.unet(x.to(pipe.unet.dtype), t, encoder_hidden_states=cond).sample

    denoiser = DiscreteVDDPMDenoiser(
        velocity, pipe.scheduler.alphas_cumprod, quantize=False
    ).to(pipe.unet.device)
    steps = config["schedule"]["steps"]
    total = int(steps / config["schedule"]["hires_denoise"])

    def karras(count):
        return get_sigmas_karras(
            count,
            denoiser.sigma_min.item(),
            denoiser.sigma_max.item(),
            device=pipe.unet.device,
        )

    return pipe, denoiser, karras(steps), karras(total)[total - steps :]


def conditioning(pipe, prompt):
    tokenizer = pipe.tokenizer
    device = pipe.text_encoder.device

    def tokens(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    def encode(ids):
        ids = [tokenizer.bos_token_id, *ids[:75], tokenizer.eos_token_id]
        ids += [0] * (77 - len(ids))
        return pipe.text_encoder(torch.tensor([ids], device=device)).last_hidden_state

    positive = encode(tokens(prompt))
    embedding = ["re-badprompt", *[f"re-badprompt_{i}" for i in range(1, 16)]]
    prefix = tokenizer.convert_tokens_to_ids(embedding)
    prefix += tokens(",missing finger, extra digits, fewer digits,")
    hands = tokens("mutated hands and fingers")
    negative = encode(prefix + hands + tokens(","))

    # The author's double parentheses apply two levels of emphasis.
    weights = torch.ones(77, device=device, dtype=torch.float32)
    start = 1 + len(prefix)
    weights[start : start + len(hands)] = 1.1**2
    weighted = negative * weights[None, :, None]
    weighted = weighted * (negative.mean() / weighted.mean())
    return torch.cat((positive, weighted.to(negative.dtype)))


@torch.inference_mode()
def generate(model, prompt, *, seed, width, height, guidance_scale, hires_scale):
    pipe, denoiser, base_sigmas, hires_sigmas = model
    context = conditioning(pipe, prompt)
    device = pipe.unet.device

    def guided(x, sigma):
        positive, negative = denoiser(
            torch.cat((x, x)), sigma.repeat(2), cond=context
        ).chunk(2)
        return negative + (positive - negative) * guidance_scale

    def noise(h, w):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(
            (1, 4, h // 8, w // 8), generator=generator, dtype=torch.float16
        ).to(device)

    low = sample_dpmpp_2m(
        guided, noise(height, width) * base_sigmas[0], base_sigmas, disable=True
    )
    second = noise(int(height * hires_scale), int(width * hires_scale))
    resized = interpolate(
        low, size=second.shape[-2:], mode="bilinear", align_corners=False
    )
    high = sample_dpmpp_2m(
        guided, resized + second * hires_sigmas[0], hires_sigmas, disable=True
    )
    decoded = pipe.vae.decode(
        high.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor, return_dict=False
    )[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


if __name__ == "__main__":
    run_cli(
        load_model, Path(__file__).with_name("config.json"), __doc__, generate=generate
    )
