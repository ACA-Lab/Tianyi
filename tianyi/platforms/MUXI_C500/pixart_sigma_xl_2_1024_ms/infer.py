"""Generate images with PixArt-Sigma XL/2 1024 MS on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, PixArtSigmaPipeline
from torch.nn import functional as F

from tianyi.models import pixart
from tianyi.models.pixart_sigma_xl_2_1024_ms import infer
from tianyi.models.text_to_image import run_cli


def patch_projection(layer, inputs, output):
    # Round the convolution before adding the FP16 bias.
    x = inputs[0].cpu().contiguous().float()
    patches = F.conv2d(x, layer.weight.cpu().float(), stride=layer.stride)
    patches = patches.half() + layer.bias.cpu()[None, :, None, None]
    return output.copy_(patches)


def project(x, layer):
    # The two halves of the dot product meet at an FP16 rounding boundary.
    left, right = x.chunk(2, dim=-1)
    first, second = layer.weight.cpu().float().chunk(2, dim=1)
    partial = F.linear(left, first).half().float()
    return (partial + F.linear(right, second) + layer.bias.cpu().float()).half()


def attention_tile(query, key, value):
    # Accumulate the online softmax in reverse key order, 64 keys at a time.
    query = query.float()
    maximum = -torch.inf
    total = weighted = 0.0
    for start in reversed(range(0, key.size(-2), 64)):
        tile = slice(start, start + 64)
        logits = query @ key[:, :, tile].float().transpose(-1, -2)
        logits *= query.size(-1) ** -0.5
        peak = logits.amax(-1, keepdim=True)
        peak = peak.clamp_min(maximum)
        scale = (maximum - peak).exp()
        weights = (logits - peak).exp()
        weighted = weighted * scale + weights.half().float() @ value[:, :, tile].float()
        total = total * scale + weights.sum(-1, keepdim=True)
        maximum = peak
    return (weighted / total).half()


def first_attention(
    attn, hidden_states, encoder_hidden_states=None, attention_mask=None
):
    x = hidden_states.cpu().float()
    q, k, v = (
        project(x, layer).unflatten(-1, (attn.heads, -1)).transpose(1, 2).contiguous()
        for layer in (attn.to_q, attn.to_k, attn.to_v)
    )
    out = torch.empty_like(q)
    for start in range(0, attn.heads, 4):
        heads = slice(start, start + 4)
        for row in range(0, q.size(-2), 1024):
            block = slice(row, row + 1024)
            out[:, heads, block] = attention_tile(
                q[:, heads, block], k[:, heads], v[:, heads]
            )
    out = out.transpose(1, 2).reshape_as(hidden_states).to(hidden_states.device)
    return attn.to_out[1](attn.to_out[0](out))


def load_pipeline(config):
    pipe = pixart.load_pipeline(
        config,
        pipeline_class=PixArtSigmaPipeline,
        scheduler_class=DPMSolverMultistepScheduler,
    )
    transformer = pipe.transformer
    transformer.pos_embed.proj.register_forward_hook(patch_projection)
    transformer.transformer_blocks[0].attn1.set_processor(first_attention)
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
