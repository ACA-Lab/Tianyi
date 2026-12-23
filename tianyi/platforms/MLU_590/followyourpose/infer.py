"""Turn a pose track and a prompt into an eight-frame GIF on MLU590."""

from functools import partial

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.followyourpose.pose import get_skeleton
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def spatial_attention(layer, query, key, value, mask):
    if mask is not None:
        mask = mask.expand(query.size(0), query.size(1), key.size(1))
    batches = []
    for start in range(0, query.size(0), 8):
        heads = slice(start, start + 8)
        keys = key[heads].transpose(1, 2)
        blocks = []
        for left in range(0, query.size(1), 1024):
            rows = slice(left, left + 1024)
            scores = torch.bmm(query[heads, rows], keys) * layer.scale
            if mask is not None:
                scores = scores + mask[heads, rows]
            blocks.append(torch.bmm(scores.softmax(dim=-1), value[heads]))
        batches.append(torch.cat(blocks, dim=1))
    return layer.reshape_batch_dim_to_heads(torch.cat(batches))


def fp32_conv(forward, *args):
    previous = torch.backends.cnnl.allow_tf32
    try:
        torch.backends.cnnl.allow_tf32 = False
        return forward(*args)
    finally:
        torch.backends.cnnl.allow_tf32 = previous


def initial_noise(
    prepare, batch, channels, frames, height, width, dtype, device, generator, latents
):
    # Keep the generator position after the pipeline's first draw.
    draw = prepare(
        batch, channels, frames, height, width, dtype, device, generator, latents
    )
    noise, _ = normal_noise(generator.initial_seed(), draw.numel())
    return torch.from_numpy(noise).reshape(draw.shape).to(device)


def prepare_pipeline(pipe):
    from followyourpose.models.attention import BasicTransformerBlock

    pipe.get_skeleton = get_skeleton
    pipe.prepare_latents = partial(initial_noise, pipe.prepare_latents)
    for conv in (pipe.unet.conv_in, pipe.unet.conv_out):
        conv._conv_forward = partial(fp32_conv, conv._conv_forward)
    for block in pipe.unet.modules():
        if isinstance(block, BasicTransformerBlock):
            # Only spatial attention uses xFormers in the original model.
            for layer in (block.attn1, block.attn2):
                if layer is not None:
                    layer._use_memory_efficient_attention_xformers = True
                    layer._memory_efficient_attention_xformers = partial(
                        spatial_attention, layer
                    )


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.followyourpose.infer import main

    main(device="mlu:0", prepare=prepare_pipeline)
