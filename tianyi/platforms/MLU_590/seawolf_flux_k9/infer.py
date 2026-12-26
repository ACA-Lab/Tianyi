"""Generate images with the Seawolf K9 adapter on MLU590."""

import sys
from pathlib import Path
from types import MethodType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def t5_norm(self, hidden_states):
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    normalized = hidden_states * torch.rsqrt(variance + self.eps)
    return self.weight * normalized.to(self.weight.dtype)


def load_pipeline(config):
    from tianyi.models.seawolf_flux_k9.infer import load_pipeline as load_flux

    pipe = load_flux(config, device="mlu:0")
    encoder = pipe.text_encoder_2.encoder
    norms = [layer.layer_norm for block in encoder.block for layer in block.layer]
    for norm in [*norms, encoder.final_layer_norm]:
        if type(norm).__name__ == "FusedRMSNorm":
            norm.forward = MethodType(t5_norm, norm)
    return pipe


if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/seawolf_flux_k9/config.json"
    run_cli(load_pipeline, config, __doc__)
