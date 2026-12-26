"""Run the Children’s Drawings LoRA on MetaX C500."""

from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_z_image
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from tianyi.models.z_image_lora import load_rank_scaled_lora
from tianyi.models.z_image_turbo_childrens_drawings import infer
from tianyi.platforms.MUXI_C500._matmul import matmul

generate_shard = infer.generate_shard
dispatch = transformer_z_image.dispatch_attention_fn
sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


def image_attention(q, k, v, **kwargs):
    with torch.autocast(q.device.type, enabled=False):
        return dispatch(q.float(), k.float(), v.float(), **kwargs).to(q.dtype)


def text_attention(layer, q, k, v, attention_mask=None, **kwargs):
    if attention_mask is not None and attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    with torch.autocast(q.device.type, enabled=False):
        output, weights = sdpa(
            layer, q.float(), k.float(), v.float(), attention_mask, **kwargs
        )
    return output.to(q.dtype), weights


def project_patches(layer, inputs, output):
    # Add the bias before rounding the patch embeddings back to BF16.
    projected = matmul(inputs[0], layer.weight.T)
    return (projected + layer.bias.detach().cpu().float()).to(output)


def load_adapter(pipe, filename, name):
    load_rank_scaled_lora(pipe, filename, name)
    pipe.transformer.all_x_embedder["2-1"].register_forward_hook(project_patches)


def generate_c500(*args):
    with (
        patch.object(infer, "load_rank_scaled_lora", load_adapter),
        patch.object(transformer_z_image, "dispatch_attention_fn", image_attention),
        patch.dict(ALL_ATTENTION_FUNCTIONS, sdpa=text_attention),
    ):
        generate_shard(*args)


if __name__ == "__main__":
    infer.generate_shard = generate_c500
    infer.main()
