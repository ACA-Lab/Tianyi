"""Generate images with Midjourney v6 LoRA on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.models.midjourney_v6_lora import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_lora_projections


def project_rank(layer, x):
    # Pad only the output units of the low-rank projection.
    weight = F.pad(layer.weight, (0, 0, 0, 128 - layer.out_features))
    return F.linear(x, weight)[..., : layer.out_features].contiguous()


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_lora_projections(pipe.unet)
    for name, layer in pipe.unet.named_modules():
        if (
            ".ff.net.2.lora_A." in name
            and type(layer) is torch.nn.Linear
            and layer.bias is None
            and layer.in_features == 5120
            and layer.out_features < 128
        ):
            layer.forward = partial(project_rank, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, infer.CONFIG, __doc__)
