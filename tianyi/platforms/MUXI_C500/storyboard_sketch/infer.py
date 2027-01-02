"""Generate Storyboard Sketch images with SDXL on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from peft.tuners.lora import model as lora

from tianyi.models.storyboard_sketch import infer
from tianyi.platforms.MUXI_C500._sd15_projections import (
    attention_output,
    feed_forward,
    project,
)


def load_storyboard(config):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_storyboard(config)
    for block in pipe.text_encoder_2.text_model.encoder.layers:
        layer = getattr(block.mlp.fc2, "base_layer", block.mlp.fc2)
        layer.forward = partial(feed_forward, layer, counts=(77, 512))
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear or layer.bias is None:
            continue
        name = name.removesuffix(".base_layer")
        shape = (layer.in_features, layer.out_features)
        if name in (
            "time_embedding.linear_2",
            "add_embedding.linear_2",
        ) or name.endswith(".time_emb_proj"):
            layer.forward = partial(project, layer, rows=8, columns=128)
        elif name.endswith((".to_out.0", ".proj_out")) and shape == (640, 640):
            layer.forward = partial(attention_output, layer)
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            layer.forward = partial(feed_forward, layer, counts=(77, 512))
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_storyboard, Path(infer.__file__).with_name("config.json"), __doc__
    )
