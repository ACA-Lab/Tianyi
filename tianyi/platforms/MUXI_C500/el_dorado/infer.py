"""Generate images with El Dorado on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.el_dorado import infer
from tianyi.platforms.MUXI_C500._sd15_projections import project


def attention_output(layer, x):
    values = x.reshape(-1, layer.in_features)
    if len(values) != 2048:
        return F.linear(x, layer.weight, layer.bias)
    weight = F.pad(layer.weight, (0, 0, 0, 16))
    bias = F.pad(layer.bias, (0, 16))
    return F.linear(values, weight, bias)[:, :640].contiguous().view_as(x)


def feed_forward(layer, x):
    values = x.reshape(-1, layer.in_features)
    if len(values) != 128:
        return F.linear(x, layer.weight, layer.bias)
    return project(layer, x, rows=192, columns=640)


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    for name, layer in pipe.unet.named_modules():
        if name == "time_embedding.linear_2" or name.endswith(".time_emb_proj"):
            layer.forward = partial(project, layer, rows=8, columns=128)
        elif (
            name.endswith(".to_out.0")
            and layer.in_features == layer.out_features == 640
        ):
            layer.forward = partial(attention_output, layer)
    layer = pipe.unet.mid_block.attentions[0].transformer_blocks[0].ff.net[2]
    layer.forward = partial(feed_forward, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
