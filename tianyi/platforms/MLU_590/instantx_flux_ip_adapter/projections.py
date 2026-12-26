"""Match the A100 accumulation order for the adapter and its encoders."""

from functools import partial

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def patch_embedding(x, *, layer):
    # SigLIP uses 27 by 27 non-overlapping patches with a 14-pixel stride.
    patches = x[:, :, :378, :378].reshape(1, 3, 27, 14, 27, 14)
    patches = patches.permute(0, 1, 3, 5, 2, 4).contiguous().view(588, 729).float()
    weights = layer.weight.flatten(1).t().contiguous().float()
    output = x.new_zeros((1152, 729), dtype=torch.float32)
    for channel in range(588):
        output.addcmul_(weights[channel, :, None], patches[channel, None, :])
    return (output.bfloat16() + layer.bias[:, None]).view(1, 1152, 27, 27)


def t5_linear(x, *, layer, width):
    # Round the accumulator after each split of the input channels.
    with torch.autocast(x.device.type, enabled=False):
        total = None
        for a, w in zip(x.split(width, -1), layer.weight.split(width, -1), strict=True):
            value = F.linear(a.float(), w.float())
            total = (value if total is None else total.float() + value).bfloat16()
        return total


def split_linear(x, *, layer, width):
    with torch.autocast(x.device.type, enabled=False):
        total = None
        for a, w in zip(x.split(width, -1), layer.weight.split(width, -1), strict=True):
            value = F.linear(a.contiguous(), w.contiguous()).float()
            total = value if total is None else total + value
        output = total.bfloat16()
        return output if layer.bias is None else output + layer.bias


def feed_forward(x, *, layer):
    with torch.autocast(x.device.type, enabled=False):
        left, right = x.chunk(2, dim=-1)
        w1, w2 = layer.weight.chunk(2, dim=-1)
        a = F.linear(left.contiguous(), w1.contiguous())
        b = F.linear(right.float(), w2.float())
        return (a.float() + b + layer.bias.float()).bfloat16()


def condition_vector(layer):
    # The single-stream blocks project one 3072-element vector per step.
    weight = layer.weight.detach().cpu().t().float().contiguous()
    bias = layer.bias.detach().float().cpu()

    def forward(x):
        return (project(x.cpu(), weight) + bias).bfloat16().to(x.device)

    return forward


def install_projections(adapter):
    patch = adapter.image_encoder.vision_model.embeddings.patch_embedding
    patch.forward = partial(patch_embedding, layer=patch)
    for index, block in enumerate(adapter.pipe.text_encoder_2.encoder.block):
        if index < 4:
            for name in "qkvo":
                layer = getattr(block.layer[0].SelfAttention, name)
                layer.forward = partial(t5_linear, layer=layer, width=1408)
        layer = block.layer[1].DenseReluDense.wo
        layer.forward = partial(t5_linear, layer=layer, width=3456)

    transformer = adapter.pipe.transformer
    for processor in transformer.attn_processors.values():
        for layer in (processor.to_k_ip, processor.to_v_ip):
            layer.forward = partial(split_linear, layer=layer, width=1024)
    for block in transformer.transformer_blocks:
        for layer in (block.ff.net[2], block.ff_context.net[2]):
            layer.forward = partial(feed_forward, layer=layer)
    for block in transformer.single_transformer_blocks:
        block.norm.linear.forward = condition_vector(block.norm.linear)
    transformer.proj_out.forward = partial(
        split_linear, layer=transformer.proj_out, width=640
    )
