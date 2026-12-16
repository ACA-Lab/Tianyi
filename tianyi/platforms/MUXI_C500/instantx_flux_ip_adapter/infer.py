"""Generate images with the InstantX FLUX IP-Adapter on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.instantx_flux_ip_adapter import infer


def t5_projection(layer, chunk_size, x):
    # Round each partial sum to BF16 at the same channel boundaries as A100.
    total = 0
    for start in range(0, x.shape[-1], chunk_size):
        channels = slice(start, start + chunk_size)
        part = F.linear(x[..., channels].float(), layer.weight[:, channels].float())
        total = (total + part).bfloat16().float()
    return total.bfloat16()


def patch_embedding(conv, pixels):
    patches = F.conv2d(pixels.float(), conv.weight.float(), stride=conv.stride)
    # Round to nearest even before adding the BF16 bias on C500.
    bits = patches.contiguous().view(torch.int32)
    rounded = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).to(torch.int16)
    return rounded.view(torch.bfloat16) + conv.bias[None, :, None, None]


def siglip_attention(layer, hidden_states, attention_mask=None, **kwargs):
    shape = (*hidden_states.shape[:2], layer.num_heads, layer.head_dim)
    query, key, value = (
        projection(hidden_states).view(shape).transpose(1, 2)
        for projection in (layer.q_proj, layer.k_proj, layer.v_proj)
    )
    scores = query.float() @ key.float().transpose(-1, -2)
    scale = 1.4426950408889634 * layer.scale
    # Accumulate softmax in reverse key tiles, rounding probabilities before V.
    maximum = None
    numerator = denominator = 0
    for start in reversed(range(0, key.size(-2), 128)):
        tile = scores[..., start : start + 128]
        peak = tile.amax(-1, keepdim=True)
        if maximum is None:
            factor = 0
        else:
            peak = torch.maximum(maximum, peak)
            factor = torch.exp2((maximum - peak) * scale)
        weights = torch.exp2(tile * scale - peak * scale)
        values = value[..., start : start + 128, :].float()
        numerator = numerator * factor + weights.bfloat16().float() @ values
        denominator = denominator * factor + weights.sum(-1, keepdim=True)
        maximum = peak
    output = (numerator / denominator).bfloat16().transpose(1, 2)
    return layer.out_proj(output.reshape_as(hidden_states)), None


def load_pipeline(config):
    adapter, reference = infer.load_pipeline(config)
    for index, block in enumerate(adapter.pipe.text_encoder_2.encoder.block):
        output = block.layer[1].DenseReluDense.wo
        output.forward = partial(t5_projection, output, 3456)
        if index < 4:
            attention = block.layer[0].SelfAttention
            for layer in (attention.q, attention.k, attention.v, attention.o):
                layer.forward = partial(t5_projection, layer, 1408)

    vision = adapter.image_encoder.vision_model
    conv = vision.embeddings.patch_embedding
    conv.forward = partial(patch_embedding, conv)
    for block in vision.encoder.layers:
        block.self_attn.forward = partial(siglip_attention, block.self_attn)
    return adapter, reference


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        torch.inference_mode()(infer.generate),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
