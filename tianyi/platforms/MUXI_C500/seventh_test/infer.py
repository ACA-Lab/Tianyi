"""Generate images with 7th Test on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.seventh_test import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_clip_attention
from tianyi.platforms.MUXI_C500._sd15_projections import project_blocks


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config, device="cuda:0")
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear or layer.bias is None:
            continue
        shape = (layer.in_features, layer.out_features)
        if layer.in_features == 1280 and (
            name == "time_embedding.linear_2" or name.endswith(".time_emb_proj")
        ):
            rows, columns = 8, 128
        elif shape == (640, 640):
            rows, columns = 2048, 672
        elif shape == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(project_blocks, layer, rows=rows, columns=columns)
    use_clip_attention(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
