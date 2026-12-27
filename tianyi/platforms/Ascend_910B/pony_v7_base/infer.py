"""Run the Pony V7 Base ComfyUI graph on Ascend 910B."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.Ascend_910B.comfy_sd import main, sample_images
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def split_linear(layer, width, x):
    # A100 rounds the partial sums of these projections to FP16.
    total = None
    for inputs, weight in zip(
        x.split(width, dim=-1), layer.weight.split(width, dim=1), strict=True
    ):
        part = F.linear(inputs.float(), weight.float())
        total = (part if total is None else part + total.float()).half()
    return total


def decode_conv(layer, x):
    bias = layer.bias.float() if layer.bias is not None else None
    return F.conv2d(
        x.float(),
        layer.weight.float(),
        bias,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    ).bfloat16()


def adapt_precision(transformer, decoder):
    for block in transformer.double_layers:
        for layer in (
            block.modC[1],
            block.modX[1],
            block.attn.w1q,
            block.attn.w1k,
            block.attn.w1v,
            block.attn.w1o,
            block.mlpC.c_fc1,
            block.mlpC.c_fc2,
            block.mlpX.c_fc1,
            block.mlpX.c_fc2,
        ):
            layer.forward = partial(split_linear, layer, 1536)
        layer = block.mlpC.c_proj
        layer.forward = partial(split_linear, layer, 1664)
    for block in transformer.single_layers:
        layer = block.modCX[1]
        layer.forward = partial(split_linear, layer, 1536)
    for layer in decoder.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.forward = partial(decode_conv, layer)


@torch.inference_mode()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_cond import T5TokenizerOptions

    model = nodes.CheckpointLoaderSimple().load_checkpoint(**graph["1"]["inputs"])[0]
    clip = nodes.CLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    options = {k: v for k, v in graph["3"]["inputs"].items() if k != "clip"}
    clip = T5TokenizerOptions.execute(clip, **options)[0]
    vae = nodes.VAELoader().load_vae(**graph["6"]["inputs"])[0]
    adapt_precision(model.model.diffusion_model, vae.first_stage_model.decoder)
    with cpu_generator():
        sample_images(
            requests,
            model,
            clip,
            vae,
            negative_prompt=graph["5"]["inputs"]["text"],
            latent=graph["7"]["inputs"],
            sampler=graph["8"]["inputs"],
        )


if __name__ == "__main__":
    main("pony_v7_base", render)
