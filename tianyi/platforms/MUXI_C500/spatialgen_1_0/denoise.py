"""SpatialGen uses different precision paths for depth estimation and synthesis."""

from contextlib import ExitStack
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.spatialgen_1_0.text import text_output


def group_norm(layer, x):
    groups = layer.num_groups
    result = torch.empty_like(x)
    with torch.autocast(x.device.type, enabled=False):
        for start in range(0, len(x), 4):
            batch = x[start : start + 4]
            data = batch.float().reshape(
                len(batch), groups, layer.num_channels // groups, -1
            )
            mean = data.mean((2, 3), keepdim=True).half().float()
            variance = data.var((2, 3), correction=0, keepdim=True)
            inv = (variance + layer.eps).rsqrt().half().float()
            scale = inv * layer.weight.float().reshape(1, groups, -1, 1)
            shift = layer.bias.float().reshape(1, groups, -1, 1) - scale * mean
            result[start : start + 4] = torch.addcmul(shift, data, scale).reshape_as(
                batch
            )
    return result


def encode_conv(layer, x):
    # Round to FP16 before adding the bias in the first RGB encoder pass.
    y = F.conv2d(
        x.float(),
        layer.weight.float(),
        None,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    ).half()
    if layer.bias is not None:
        y += layer.bias.reshape(1, -1, 1, 1)
    return y


def override(stack, module, forward):
    module.forward = partial(forward, module)
    stack.callback(delattr, module, "forward")


def first_image(vae, image):
    with ExitStack() as stack, torch.autocast("cpu", enabled=False):
        for part in (vae.encoder, vae.quant_conv):
            stack.callback(part.to, next(part.parameters()).device)
            part.cpu()
            for name, layer in part.named_modules():
                if isinstance(layer, torch.nn.Conv2d):
                    override(stack, layer, encode_conv)
                elif name.startswith("down_blocks.3.") and isinstance(
                    layer, torch.nn.GroupNorm
                ):
                    override(stack, layer, group_norm)
        latents = vae.encode(image.cpu()).latent_dist.mode()
        return (latents * vae.config.scaling_factor).to(image)


def conv_windows(x):
    return (
        F.pad(x, (1, 1, 1, 1)).unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 1, 4, 5)
    )


def unet_input(layer, args, output):
    def pack(x):
        # Align the 25 input channels to a 32-channel tile.
        return F.pad(x.flatten(-2).transpose(-2, -1), (0, 7)).reshape(-1, 288)

    x = args[0].cpu().contiguous()
    weight = pack(layer.weight.cpu())
    bias = layer.bias.cpu()
    result = torch.empty_like(output, device="cpu")
    for start in range(0, len(x), 8):
        windows = conv_windows(x[start : start + 8])
        y = matmul(pack(windows), weight.T).half() + bias
        result[start : start + 8] = y.reshape(*windows.shape[:3], -1).permute(
            0, 3, 1, 2
        )
    return result.to(output)


def depth_output(layer, args, output):
    def pack(x):
        return x.reshape(-1, 4, 32, 9).transpose(2, 3).reshape(-1, 1152)

    if len(args[0]) != 1:
        return
    weight = F.pad(pack(layer.weight.cpu()), (0, 0, 0, 12))
    bias = layer.bias.cpu()
    windows = conv_windows(args[0].cpu())[0]
    result = torch.empty_like(output, device="cpu")
    for start in range(0, len(windows), 16):
        rows = windows[start : start + 16]
        y = matmul(pack(rows), weight.T)[:, :4].half() + bias
        result[0, :, start : start + 16] = y.reshape(*rows.shape[:2], 4).permute(
            2, 0, 1
        )
    return result.to(output)


def projection_hook():
    # All target views share the same positive and negative text embeddings.
    previous = projected = None

    def project(layer, args, output):
        nonlocal previous, projected
        x = args[0].cpu().contiguous()
        if previous is None or not torch.equal(previous, x):
            unique, order = torch.unique(
                x.view(torch.int16), dim=0, return_inverse=True
            )
            y = matmul(unique.view(x.dtype).flatten(0, 1), layer.weight.T)
            projected = y.half().reshape(*unique.shape[:2], -1)[order]
            previous = x
        return projected.to(output)

    return project


def run_pass(pipeline, *, depth=False, **kwargs):
    with ExitStack() as stack:
        stack.enter_context(
            pipeline.text_encoder.register_forward_hook(text_output, with_kwargs=True)
        )
        for name, layer in pipeline.unet.named_modules():
            if name.endswith((".attn2.to_k", ".attn2.to_v")):
                stack.enter_context(layer.register_forward_hook(projection_hook()))
            if depth and isinstance(layer, torch.nn.GroupNorm):
                override(stack, layer, group_norm)
        if depth:
            stack.enter_context(pipeline.unet.conv_in.register_forward_hook(unet_input))
            stack.enter_context(
                pipeline.depth_vae.decoder.conv_out.register_forward_hook(depth_output)
            )
            pipeline.first_rgb = True
        return pipeline(**kwargs)
