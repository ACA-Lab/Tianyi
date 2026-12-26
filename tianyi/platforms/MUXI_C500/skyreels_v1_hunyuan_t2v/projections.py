"""Match the accumulation order of the A100 SkyReels projections."""

import torch

from tianyi.platforms.MUXI_C500._matmul import matmul


def patch_projection(layer, inputs, output):
    # Both guidance branches see the same image before the first block.
    x = inputs[0][0].cpu()
    channels, frames, height, width = x.shape
    patches = x.reshape(channels, frames, height // 2, 2, width // 2, 2)
    patches = patches.permute(1, 2, 4, 3, 5, 0).flatten(3).flatten(1, 2)
    weight = layer.weight.cpu().flatten(2).permute(2, 1, 0).flatten(0, 1)
    bias = layer.bias.cpu()
    projected = torch.stack(
        [matmul(frame, weight).bfloat16() + bias for frame in patches]
    )
    projected = projected.view(frames, height // 2, width // 2, -1).movedim(-1, 0)
    return output.copy_(projected)


def first_linear(layer, inputs, output):
    # Each 64-column partial sum rounds to BF16 before reduction.
    x = inputs[0].cpu()
    weight = layer.weight.dequantize().cpu().T
    parts = [
        matmul(chunk, block).bfloat16()
        for chunk, block in zip(x.split(64, -1), weight.split(64), strict=True)
    ]
    return (torch.stack(parts).sum(0) + layer.bias.cpu()).to(output)


def second_linear(layer, inputs, output):
    # Alternating 32-column tiles feed two separate accumulators.
    def split(x):
        return (
            x.cpu().unflatten(-1, (-1, 2, 32)).transpose(-3, -2).flatten(-2).unbind(-2)
        )

    left, right = split(inputs[0])
    first, second = split(layer.weight.dequantize())
    value = matmul(left, first.T) + layer.bias.cpu()
    return (value + matmul(right, second.T)).to(output)


def attention_linear(layer, inputs, output):
    x = inputs[0].flatten(0, 1)
    weight = layer.weight.dequantize().bfloat16()
    value = matmul(x, weight.T) + layer.bias.cpu()
    return value.reshape_as(output).to(output)


def install_projections(transformer):
    transformer.x_embedder.proj.register_forward_hook(patch_projection)
    for embedder in (
        transformer.time_text_embed.timestep_embedder,
        transformer.time_text_embed.guidance_embedder,
        transformer.context_embedder.time_text_embed.timestep_embedder,
    ):
        embedder.linear_1.register_forward_hook(first_linear)
        embedder.linear_2.register_forward_hook(second_linear)

    for block in transformer.context_embedder.token_refiner.refiner_blocks:
        attn = block.attn
        for layer in (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0]):
            layer.register_forward_hook(attention_linear)
