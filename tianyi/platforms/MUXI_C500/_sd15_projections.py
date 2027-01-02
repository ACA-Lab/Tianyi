"""Fixed-size UNet projections for Stable Diffusion on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.models import stable_diffusion


def project(layer, x, *, rows, columns, tile_rows=False):
    if tile_rows and (x.dtype != torch.float16 or not x.is_contiguous()):
        return F.linear(x, layer.weight, layer.bias)
    values = x.reshape(-1, layer.in_features)
    count = len(values)
    if count > rows and not tile_rows:
        return F.linear(x, layer.weight, layer.bias)

    # Pad only independent rows and outputs so each FP16 dot product stays intact.
    if count < rows:
        values = F.pad(values, (0, 0, 0, rows - count))
    weight, bias = layer.weight, layer.bias
    padding = -layer.out_features % columns
    if padding:
        weight = F.pad(weight, (0, 0, 0, padding))
        if bias is not None:
            bias = F.pad(bias, (0, padding))

    def linear(block):
        parts = []
        for i, w in enumerate(weight.split(columns)):
            b = bias[i * columns : (i + 1) * columns] if bias is not None else None
            parts.append(F.linear(block, w, b))
        return torch.cat(parts, dim=1)

    if tile_rows:
        output = torch.cat([linear(block) for block in values.split(rows)])
    else:
        output = linear(values)
    output = output[:count, : layer.out_features].contiguous()
    return output.view(*x.shape[:-1], layer.out_features)


def project_blocks(layer, x, *, rows, columns):
    # Pad the last block as well so it uses the same reduction as the first.
    if x.dtype != torch.float16 or layer.weight.dtype != x.dtype:
        return F.linear(x, layer.weight, layer.bias)
    values = x.reshape(-1, layer.in_features)
    blocks = [
        project(layer, block, rows=rows, columns=columns)
        for block in values.split(rows)
    ]
    return torch.cat(blocks).view(*x.shape[:-1], layer.out_features)


def bind_projection(name, layer):
    shape = (layer.in_features, layer.out_features)
    if name == "time_embedding.linear_2" or name.endswith(".time_emb_proj"):
        layer.forward = partial(project, layer, rows=8, columns=128)
    elif name.endswith(".to_out.0") and shape == (640, 640):
        layer.forward = partial(project, layer, rows=2048, columns=656)
    elif name.endswith(".ff.net.2") and shape == (5120, 1280):
        layer.forward = partial(project, layer, rows=192, columns=640)


def use_fixed_projections(unet):
    for name, layer in unet.named_modules():
        if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
            bind_projection(name, layer)


def use_lora_projections(unet):
    for name, layer in unet.named_modules():
        if type(layer) is torch.nn.Linear and layer.bias is not None:
            bind_projection(name.removesuffix(".base_layer"), layer)


def load_tiled_pipeline(
    config, *, loader=stable_diffusion.load_pipeline, outputs=(".to_out.0",)
):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = loader(config)
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear or layer.bias is None:
            continue
        width, channels = layer.in_features, layer.out_features
        if width == 1280 and (
            name == "time_embedding.linear_2" or name.endswith(".time_emb_proj")
        ):
            rows, columns = 8, 128
        elif width == channels == 640 and name.endswith(outputs):
            rows, columns = 2048, 672
        elif (width, channels) == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(
            project, layer, rows=rows, columns=columns, tile_rows=True
        )
    return pipe


def input_projection(layer, x):
    values = x.reshape(-1, layer.in_features)
    if len(values) > 8192:
        return F.linear(x, layer.weight, layer.bias)
    return (F.linear(values, layer.weight) + layer.bias).view_as(x)


def output_conv(layer, x):
    # Pack each 3×3 patch and its kernel in the same groups of 32 channels.
    def pack(tensor):
        return tensor.reshape(-1, 10, 32, 9).transpose(2, 3).reshape(-1, 2880)

    rows = 4320
    patches = pack(F.unfold(x, 3, padding=1).transpose(1, 2))
    padded = F.pad(patches, (0, 0, 0, -len(patches) % rows))
    weight = pack(layer.weight)
    result = torch.cat([block @ weight.T for block in padded.split(rows)])
    result = result[: len(patches)] + layer.bias
    height, width = x.shape[-2:]
    return (
        result.view(len(x), height, width, layer.out_channels)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def use_spatial_projections(unet):
    use_fixed_projections(unet)
    for name, layer in unet.named_modules():
        if not isinstance(layer, torch.nn.Linear) or layer.bias is None:
            continue
        if name.endswith(".proj_in") and layer.in_features == layer.out_features == 320:
            layer.forward = partial(input_projection, layer)
        elif (
            name.endswith(".proj_out")
            and layer.in_features == layer.out_features == 640
        ):
            layer.forward = partial(project, layer, rows=2048, columns=656)
    unet.conv_out.forward = partial(output_conv, unet.conv_out)


def feed_forward(layer, x, *, counts=None):
    values = x.reshape(-1, layer.in_features)
    if counts is not None and len(values) not in counts:
        return F.linear(x, layer.weight, layer.bias)
    # Each 128-row slice runs in a 192-row GEMM on C500.
    blocks = [
        project(layer, block, rows=192, columns=640) for block in values.split(128)
    ]
    return torch.cat(blocks).view(*x.shape[:-1], layer.out_features)


def attention_output(layer, x):
    if x.numel() != 2048 * layer.in_features:
        return F.linear(x, layer.weight, layer.bias)
    return project(layer, x, rows=2048, columns=656)
