"""Generate images with the Papercut SDXL LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.papercut_sdxl import infer
from tianyi.platforms.MUXI_C500._sd15_projections import feed_forward, project


def low_rank_output(layer, x):
    return torch.cat(
        [F.linear(x, weight) for weight in layer.weight.split(1280)], dim=-1
    )


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    for block in pipe.text_encoder_2.text_model.encoder.layers:
        layer = getattr(block.mlp.fc2, "base_layer", block.mlp.fc2)
        layer.forward = partial(feed_forward, layer)
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear:
            continue
        name = name.removesuffix(".base_layer")
        shape = (layer.in_features, layer.out_features)
        if layer.bias is None:
            if ".ff.net.0.proj.lora_B." in name and shape == (64, 10240):
                layer.forward = partial(low_rank_output, layer)
        elif name in (
            "time_embedding.linear_2",
            "add_embedding.linear_1",
            "add_embedding.linear_2",
        ) or name.endswith(".time_emb_proj"):
            layer.forward = partial(project, layer, rows=8, columns=128)
        elif name.endswith((".to_out.0", ".proj_out", ".proj_in")) and shape == (
            640,
            640,
        ):
            layer.forward = partial(project, layer, rows=2048, columns=656)
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            layer.forward = partial(feed_forward, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
