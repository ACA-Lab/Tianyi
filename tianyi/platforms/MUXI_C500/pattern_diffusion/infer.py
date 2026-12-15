"""Generate Pattern Diffusion images on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models import stable_diffusion
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/pattern_diffusion/config.json"


def widen_residual(layer, inputs):
    hidden, *rest = inputs
    return (hidden.float(), *rest)


def clip_layer_norm(layer, hidden):
    # CLIP rounds each residual to FP16 before computing LayerNorm in FP32.
    return F.layer_norm(
        hidden.half().float(),
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).half()


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = stable_diffusion.load_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    text_model = pipe.text_encoder.text_model
    text_model.encoder.layers[0].register_forward_pre_hook(widen_residual)
    for layer in text_model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    pipe.unet.forward = sdpa_kernel(SDPBackend.MATH)(pipe.unet.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
