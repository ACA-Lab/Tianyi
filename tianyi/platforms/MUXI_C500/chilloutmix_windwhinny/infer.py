"""Generate images with windwhinny's ChilloutMix on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.chilloutmix_windwhinny import infer
from tianyi.platforms.MUXI_C500._sd15_projections import (
    attention_output,
    feed_forward,
    project,
)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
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

    mid = pipe.unet.mid_block.attentions[0].transformer_blocks[0].ff.net[2]
    mid.forward = partial(feed_forward, mid, counts=(128,))
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
