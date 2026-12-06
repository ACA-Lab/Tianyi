"""Load DeepFloyd IF stage II with native T5 RMSNorm on MLU590."""

import sys

import torch
from diffusers.pipelines import deepfloyd_if
from transformers.models.t5 import modeling_t5

from tianyi.models import deepfloyd_if_sr
from tianyi.platforms.MLU_590.precision import set_precision


class T5LayerNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


def load(config):
    # The checkpoint names its checker and watermarker under the legacy module.
    sys.modules.setdefault("deepfloyd_if", deepfloyd_if)
    modeling_t5.T5LayerNorm = T5LayerNorm
    set_precision()
    return deepfloyd_if_sr.load(config, device="mlu:0")
