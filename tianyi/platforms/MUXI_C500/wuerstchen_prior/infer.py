"""Generate Würstchen embeddings on CPU and decode them on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.pipelines.wuerstchen.modeling_wuerstchen_common import TimestepBlock

from tianyi.models import wuerstchen_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/wuerstchen_prior/config.json"


def linear(layer, x):
    # Round the product to FP16 before adding the bias.
    return F.linear(x.float(), layer.weight.float()).to(x.dtype) + layer.bias


def timestep(block, x, t):
    scale, shift = block.mapper(t)[:, :, None, None].chunk(2, dim=1)
    return (x.float() * (1 + scale.float()) + shift.float()).to(x.dtype)


def load_pipeline(config):
    pipe = wuerstchen_pipeline.load_pipeline(config)
    pipe.prior_pipe.to("cpu")
    prior = pipe.prior_pipe.prior
    prior.set_attn_processor(AttnProcessor2_0())
    for layer in prior.modules():
        if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
            layer.forward = partial(linear, layer)
        elif isinstance(layer, TimestepBlock):
            layer.forward = partial(timestep, layer)

    # Keep the prior's final subtraction and division in FP32.
    prior.out.register_forward_hook(lambda module, args, out: out.float())
    prior.register_forward_hook(lambda module, args, out: out.half())
    pipe.decoder_pipe.text_encoder.set_attn_implementation("eager")
    return pipe


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    negative_prompt,
    prior_num_inference_steps,
    prior_guidance_scale,
    num_inference_steps,
    decoder_guidance_scale,
    **size,
):
    generator = torch.Generator(generator_device).manual_seed(seed)
    prior = pipe.prior_pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=prior_num_inference_steps,
        guidance_scale=prior_guidance_scale,
        generator=generator,
        output_type="pt",
        **size,
    )
    return pipe.decoder_pipe(
        image_embeddings=prior.image_embeddings.to(pipe.decoder_pipe.device),
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=decoder_guidance_scale,
        generator=generator,
    ).images[0]


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
