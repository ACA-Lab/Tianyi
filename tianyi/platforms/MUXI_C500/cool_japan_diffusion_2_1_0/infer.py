"""Run Cool Japan Diffusion 2.1.0 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.cool_japan_diffusion_2_1_0 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import fp16_normal


def causal_attention(
    layer,
    forward,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or causal_attention_mask is None or output_attentions:
        return forward(
            hidden_states, attention_mask, causal_attention_mask, output_attentions
        )

    # CLIP builds a triangular mask here. Use the equivalent SDPA flag on C500.
    original = layer.is_causal
    layer.is_causal = True
    try:
        return forward(hidden_states)
    finally:
        layer.is_causal = original


def prepare_latents(
    prepare,
    batch_size,
    num_channels_latents,
    height,
    width,
    dtype,
    device,
    generator,
    latents=None,
):
    native = prepare(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents,
    )
    if latents is not None:
        return native
    # Keep the generator advance and use A100's first draw for PNDM.
    noise = fp16_normal(generator.initial_seed(), 0, native.shape)
    return torch.from_numpy(noise).to(device=device)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = partial(causal_attention, attention, attention.forward)
    pipe.prepare_latents = partial(prepare_latents, pipe.prepare_latents)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
