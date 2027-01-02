"""Generate images with Replicant v2.0 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler
from torch.nn import functional as F

from tianyi.models.replicant_v2_0 import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_eager_clip
from tianyi.platforms.MUXI_C500._sd15_projections import project_blocks


def project_pair(layer, x, *, rows, columns):
    if x.numel() > 2 * rows * layer.in_features:
        return F.linear(x, layer.weight, layer.bias)
    return project_blocks(layer, x, rows=rows, columns=columns)


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_embedded_single_file(
        config, scheduler_class=DPMSolverMultistepScheduler, upcast_vae=True
    )
    for name, layer in pipe.unet.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        shape = (layer.in_features, layer.out_features)
        if name == "time_embedding.linear_2" or name.endswith(".time_emb_proj"):
            rows, columns = 8, 128
        elif shape == (640, 640):
            rows, columns = 4800, 656
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(project_pair, layer, rows=rows, columns=columns)
    use_eager_clip(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
