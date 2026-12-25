"""Generate illustrations with Illustrious XL v0.1 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.illustrious_xl_v0_1 import infer


def project(layer, x):
    # Round the CLIP projection to FP16 before adding the bias.
    return F.linear(x, layer.weight) + layer.bias


def load_pipeline(config):
    pipe = infer.load_pipeline(config, upcast_vae=True)
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        for name, layer in encoder.named_modules():
            if name.endswith((".q_proj", ".k_proj", ".v_proj")):
                if type(layer) is torch.nn.Linear and layer.bias is not None:
                    layer.forward = partial(project, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
