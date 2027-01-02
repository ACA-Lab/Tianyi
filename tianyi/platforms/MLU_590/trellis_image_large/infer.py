"""Generate a mesh from a masked image with TRELLIS Image Large on MLU590."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590 import trellis_image
from tianyi.platforms.MLU_590.trellis_image_large import structure
from tianyi.platforms.MLU_590.trellis_image_large.modulation import install_modulation

CONFIG = Path(__file__).resolve().parents[3] / "models/trellis_image_large/config.json"


def project_patches(layer, x):
    # DINOv2 uses non-overlapping 14 × 14 patches. Keep the CHW reduction order.
    rows = x.reshape(1, 3, 37, 14, 37, 14).permute(0, 2, 4, 1, 3, 5).reshape(1369, 588)
    patches = F.linear(rows, layer.weight.flatten(1), layer.bias)
    return patches.reshape(1, 37, 37, -1).permute(0, 3, 1, 2).contiguous()


def project(layer, x, *, split):
    weight = layer.weight
    if split:
        # The first half of each 4096-token projection rounds before accumulation.
        mid = x.shape[-1] // 2
        first = (x[..., :mid].float() @ weight[:, :mid].float().T).half()
        y = first.float() + (x[..., mid:].float() @ weight[:, mid:].float().T)
    else:
        y = x.float() @ weight.float().T
    return (y + layer.bias.float()).half()


def latent_attention(q, k, v):
    if q.shape[-1] != 64:
        scores = q.float() @ k.float().transpose(-2, -1) * q.shape[-1] ** -0.5
        return (scores.softmax(-1) @ v.float()).to(q.dtype)
    return torch.cat(
        [attention_rows(rows, k, v) for rows in q.split(4096, dim=-2)], dim=-2
    )


def attention_rows(rows, k, v):
    # Accumulate in FP32, rounding only the unnormalized probabilities to FP16.
    x = rows.float()
    # Keep the scale and running maximum in the same order as the A100
    # softmax. The four lanes each own a pair of keys per eight columns.
    log2_scale = x.new_tensor(0.125 * 1.4426950408889634)
    peak = None
    for start in reversed(range(0, k.shape[-2], 128)):
        tile = slice(start, start + 128)
        scores = x @ k[..., tile, :].float().transpose(-2, -1)
        maximum = scores.amax(-1, keepdim=True)
        if peak is not None:
            maximum = torch.maximum(peak, maximum)
            scale = torch.exp2((peak - maximum) * log2_scale)
        weights = torch.exp2(torch.addcmul(-maximum * log2_scale, scores, log2_scale))
        padded = F.pad(weights, (0, -weights.shape[-1] % 8))
        total = padded.unflatten(-1, (-1, 4, 2)).sum(dim=(-3, -1))
        values = weights.half().float() @ v[..., tile, :].float()
        if peak is None:
            numerator, denominator = values, total
        else:
            numerator = numerator * scale + values
            denominator = denominator * scale + total
        peak = maximum
    a, b, c, d = denominator.split(1, dim=-1)
    return (numerator * ((a + c) + (b + d)).reciprocal()).half()


@contextmanager
def adapt(pipe):
    from trellis.modules.attention import full_attn
    from trellis.modules.sparse.attention import mlu_sdpa

    patch = pipe.models["image_cond_model"].patch_embed.proj
    patch.forward = partial(project_patches, patch)
    flow = pipe.models["sparse_structure_flow_model"]
    flow.input_layer.forward = partial(structure.input_projection, flow.input_layer)
    flow.t_embedder.forward = partial(structure.time_embedding, flow.t_embedder)
    for block in flow.blocks:
        for name in (
            "self_attn.to_qkv",
            "self_attn.to_out",
            "cross_attn.to_q",
            "cross_attn.to_kv",
            "cross_attn.to_out",
            "mlp.mlp.0",
            "mlp.mlp.2",
        ):
            layer = block.get_submodule(name)
            layer.forward = partial(project, layer, split=name != "cross_attn.to_kv")
    install_modulation(flow)

    dense = full_attn.sdpa
    sparse = mlu_sdpa.scaled_dot_product_attention

    # Apply the same online softmax and probability rounding to both stages.
    full_attn.sdpa = latent_attention
    mlu_sdpa.scaled_dot_product_attention = latent_attention
    try:
        with trellis_image.stable_pooling(pipe):
            yield
    finally:
        full_attn.sdpa = dense
        mlu_sdpa.scaled_dot_product_attention = sparse


def reconstruct(images, output):
    trellis_image.reconstruct(images, output, config=CONFIG, adapt=adapt)


if __name__ == "__main__":
    trellis_image.main(CONFIG, __doc__, adapt=adapt)
