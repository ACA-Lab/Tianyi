"""Generate images with the Seawolf K9 adapter on MLU590."""

from types import MethodType

import torch

from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_flux, run


def t5_norm(self, hidden_states):
    # Match Transformers' BF16 rounding before the learned scale.
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    normalized = hidden_states * torch.rsqrt(variance + self.eps)
    return self.weight * normalized.to(self.weight.dtype)


def load_pipeline(config):
    pipe = load_flux(config)
    encoder = pipe.text_encoder_2.encoder
    norms = [layer.layer_norm for block in encoder.block for layer in block.layer]
    for norm in [*norms, encoder.final_layer_norm]:
        if type(norm).__name__ == "FusedRMSNorm":
            norm.forward = MethodType(t5_norm, norm)
    return pipe


if __name__ == "__main__":
    run("seawolf_flux_k9", __doc__, loader=load_pipeline)
