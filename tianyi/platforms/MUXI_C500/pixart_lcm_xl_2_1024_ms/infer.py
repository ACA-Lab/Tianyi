"""Generate images with PixArt-LCM-XL/2 1024 MS on MetaX C500."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.pixart_lcm_xl_2_1024_ms import infer


def project(layer, x):
    # The A100 GEMM stores the first partial sum in FP16 before adding the second.
    left, right = x.flatten(0, 1).chunk(2, dim=1)
    w_left, w_right = layer.weight.chunk(2, dim=1)
    first = torch.mm(left, w_left.T, out_dtype=torch.float32)
    second = torch.mm(right, w_right.T, out_dtype=torch.float32)
    return (second + layer.bias.float() + first.half().float()).half().view_as(x)


def load_pipeline(config):
    pipe = infer.load_pipeline(
        config,
        pipeline_class=infer.PixArtAlphaPipeline,
        scheduler_class=infer.LCMScheduler,
    )
    attention = pipe.transformer.transformer_blocks[0].attn1
    forward = pipe.transformer.forward

    def denoise(*args, timestep, **kwargs):
        # Only the first LCM step uses the split projections in the C500 run.
        with ExitStack() as stack:
            if timestep.item() == 999:
                for layer in (attention.to_q, attention.to_k, attention.to_v):
                    stack.enter_context(
                        patch.object(layer, "forward", partial(project, layer))
                    )
            return forward(*args, timestep=timestep, **kwargs)

    pipe.transformer.forward = denoise
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
