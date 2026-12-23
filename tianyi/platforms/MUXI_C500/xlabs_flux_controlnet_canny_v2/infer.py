"""Generate a Canny-guided image with XLabs FLUX ControlNet v2 on MetaX C500."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.xlabs_flux_controlnet_canny_v2 import infer
from tianyi.platforms.MUXI_C500.xlabs_flux_ip_adapter.infer import draw_noise

from .projections import hint_encoder, linear, normalize


def pooled_text(clip, input_ids, **kwargs):
    # Keep the residual stream in FP32 between BF16 CLIP layers.
    model = clip.text_model
    embeddings = model.embeddings(input_ids=input_ids)
    length = input_ids.shape[1]
    mask = embeddings.new_full(
        (1, 1, length, length), torch.finfo(embeddings.dtype).min
    ).triu(1)
    state = embeddings.float()
    for layer in model.encoder.layers:
        x = layer.layer_norm1(state.bfloat16())
        state = state + layer.self_attn(x, causal_attention_mask=mask)[0].float()
        state = state + layer.mlp(layer.layer_norm2(state.bfloat16())).float()
    hidden = model.final_layer_norm(state.bfloat16())
    return {"pooler_output": hidden[:, input_ids.argmax()]}


def first_pair(layer):
    # Only the first denoising step uses host QKV for both CFG branches.
    native = layer.forward
    calls = 0

    def project(x):
        nonlocal calls
        calls += 1
        return linear(layer, x) if calls <= 2 else native(x)

    return project


def generate(pipe, request, sampling):
    from src.flux import xflux_pipeline

    control = pipe.controlnet
    clip = pipe.clip.encoder
    with ExitStack() as stack:
        stack.enter_context(patch.object(xflux_pipeline, "get_noise", draw_noise))

        def replace(layer, forward):
            stack.enter_context(patch.object(layer, "forward", forward))

        replace(clip, partial(pooled_text, clip))
        replace(control.input_hint_block, hint_encoder(control.input_hint_block))
        replace(control.pos_embed_input, partial(linear, control.pos_embed_input))
        for branch in (control, pipe.model):
            block = branch.double_blocks[0]
            replace(branch.img_in, partial(linear, branch.img_in))
            replace(block.img_norm1, normalize)
            replace(block.img_attn.qkv, first_pair(block.img_attn.qkv))
        infer.generate(pipe, request, sampling)


if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
