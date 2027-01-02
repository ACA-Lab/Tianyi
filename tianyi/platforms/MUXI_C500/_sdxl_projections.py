"""Fixed projection sizes for SDXL on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F

from ._sd15_projections import project, project_blocks


def short_projection(layer, x):
    # CLIP-G processes a single prompt and the UNet pairs both guidance branches.
    count = x.numel() // layer.in_features
    if x.dtype == torch.float16 and x.is_contiguous():
        if (
            count == 2
            and layer.in_features == 1280
            and layer.out_features in (320, 640, 1280)
        ):
            return project(layer, x, rows=8, columns=128)
        if count == 77 and (layer.in_features, layer.out_features) == (5120, 1280):
            return project(layer, x, rows=77, columns=800)
        if count == 2048 and layer.in_features == layer.out_features == 640:
            return project(layer, x, rows=2048, columns=672)
    return F.linear(x, layer.weight, layer.bias)


def use_short_projections(pipe, *, clip_layer=".mlp.fc2"):
    for component in (pipe.text_encoder_2, pipe.unet):
        for name, layer in component.named_modules():
            if type(layer) is not torch.nn.Linear or layer.bias is None:
                continue
            if (
                name in ("time_embedding.linear_2", "add_embedding.linear_2")
                or name.endswith((".time_emb_proj", clip_layer))
                or layer.in_features == layer.out_features == 640
            ):
                layer.forward = partial(short_projection, layer)


def use_lora_projections(
    pipe, *, attention_columns=672, clip_size=(77, 800), outputs=None
):
    # Bind PEFT's base layers so the adapter still runs at its configured scale.
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear or layer.bias is None:
            continue
        name = name.removesuffix(".base_layer")
        shape = (layer.in_features, layer.out_features)
        if name in (
            "time_embedding.linear_2",
            "add_embedding.linear_2",
        ) or name.endswith(".time_emb_proj"):
            rows, columns = 8, 128
        elif shape == (640, 640) and (outputs is None or name.endswith(outputs)):
            rows, columns = 2048, attention_columns
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(project_blocks, layer, rows=rows, columns=columns)

    rows, columns = clip_size
    for name, layer in pipe.text_encoder_2.named_modules():
        if (
            name.removesuffix(".base_layer").endswith(".mlp.fc2")
            and type(layer) is torch.nn.Linear
            and layer.bias is not None
            and (layer.in_features, layer.out_features) == (5120, 1280)
        ):
            layer.forward = partial(project_blocks, layer, rows=rows, columns=columns)


def load_lora_pipeline(config, loader):
    from peft.tuners.lora import model as lora

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = loader(config)
    use_lora_projections(
        pipe,
        attention_columns=656,
        clip_size=(192, 640),
        outputs=(".to_out.0", ".proj_out"),
    )
    return pipe
