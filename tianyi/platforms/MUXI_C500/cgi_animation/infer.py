"""Generate CGI Animation images with the SD 2.1 pipeline on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.cgi_animation import infer
from tianyi.platforms.MUXI_C500._clip_attention import _clip_sdpa
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def clip_attention(
    layer,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    batch, length, width = hidden_states.shape

    def heads(projection):
        return (
            projection(hidden_states)
            .view(batch, length, layer.num_heads, layer.head_dim)
            .transpose(1, 2)
            .float()
        )

    q, k, v = map(heads, (layer.q_proj, layer.k_proj, layer.v_proj))
    scores = (q @ k.transpose(-1, -2)) * layer.scale
    weights = (scores + causal_attention_mask.float()).softmax(-1)
    context = (weights @ v).half().transpose(1, 2).reshape(batch, length, width)
    return layer.out_proj(context), None


def unet_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
):
    # The UNet rounds the exponential to FP16 but sums the denominator in FP32.
    chunks = [_clip_sdpa(q, key, value, scale=scale) for q in query.split(256, dim=-2)]
    return torch.cat(chunks, dim=-2)


def packed_conv(layer, group, x):
    batch, channels, height, width = x.shape
    stride, _ = layer.stride

    def pack(tensor):
        return (
            tensor.reshape(-1, channels // group, group, 9)
            .transpose(2, 3)
            .reshape(-1, channels * 9)
        )

    patches = F.unfold(x, 3, padding=1, stride=stride).transpose(1, 2).contiguous()
    output = pack(patches) @ pack(layer.weight).T
    output = output.view(batch, height // stride, width // stride, -1)
    return output.permute(0, 3, 1, 2).contiguous() + layer.bias.view(1, -1, 1, 1)


def pack_convolutions(unet):
    # Group the channels before the kernel offsets to preserve the FP16 reduction order.
    def pack(conv, group):
        conv.forward = partial(packed_conv, conv, group)

    down, up = unet.down_blocks, unet.up_blocks
    pack(down[1].downsamplers[0].conv, 32)
    pack(down[2].downsamplers[0].conv, 1280)
    pack(up[0].upsamplers[0].conv, 32)
    pack(unet.conv_out, 32)
    for block, groups in (
        (down[2], [(64, 128), (128, 32)]),
        (down[3], [(1280, 1280)] * 2),
        (unet.mid_block, [(1280, 1280)] * 2),
        (up[0], [(2560, 1280)] * 3),
        (up[1], [(64, 128), (64, 128), (8, 128)]),
    ):
        for resnet, (first, second) in zip(block.resnets, groups, strict=True):
            pack(resnet.conv1, first)
            pack(resnet.conv2, second)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    pipe = infer.load_pipeline(config)
    text = pipe.text_encoder.text_model
    # Keep CLIP residuals in FP32 between the original FP16 layer norms.
    text.encoder.layers[0].register_forward_pre_hook(
        lambda _, args: (args[0].float(), *args[1:])
    )
    for module in text.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.register_forward_pre_hook(lambda _, args: (args[0].half(),))
    for layer in text.encoder.layers:
        layer.self_attn.forward = partial(clip_attention, layer.self_attn)

    pack_convolutions(pipe.unet)
    forward = pipe.unet.forward

    def denoise(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", unet_attention):
            return forward(*args, **kwargs)

    pipe.unet.forward = denoise
    prepare = pipe.prepare_latents

    def prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # Advance the device generator before reproducing the A100 draw at DDIM sigma 1.
        noise = prepare(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        values = normal(generator.initial_seed(), noise.numel())
        return noise.copy_(torch.from_numpy(values.astype("float16")).view_as(noise))

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
