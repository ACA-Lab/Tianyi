"""Prepare Boogu's native pipeline and model offload on MLU590."""

import os
import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(
            torch.ones(hidden_size, device=device, dtype=dtype)
        )
        self.register_parameter("bias", None)

    def forward(self, states):
        values = states.float()
        scale = 1 / torch.sqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return ((values * scale) * self.weight.float()).to(states.dtype)


def prepare_runtime(*, fp8=False):
    from boogu.utils import import_utils

    if fp8:
        os.environ.pop("device", None)
    else:
        os.environ["device"] = "mlu:0"
        sys.modules.setdefault("torchao", None)
    import_utils._flash_attn_available = False
    torch.mlu.set_device(0)
    set_precision()

    from boogu.models.transformers import block_lumina2, transformer_boogu
    from boogu.pipelines.boogu import pipeline_boogu
    from boogu.utils.validator_utils import get_device_validator

    def validate_device(additional_types=None):
        return get_device_validator([*(additional_types or ()), "mlu", "mlu:0"])

    if not fp8:
        transformer_boogu.RMSNorm = block_lumina2.RMSNorm = RMSNorm
    pipeline_boogu.get_device_validator = validate_device


def rope_forward_on_cpu(forward):
    def wrapped(
        self,
        freqs_cis,
        attention_mask,
        l_effective_ref_img_len,
        l_effective_img_len,
        ref_img_sizes,
        img_sizes,
        device,
    ):
        return forward(
            self,
            [table.cpu() for table in freqs_cis],
            attention_mask.cpu(),
            l_effective_ref_img_len,
            l_effective_img_len,
            ref_img_sizes,
            img_sizes,
            "cpu",
        )

    return wrapped


def install_complex_rotary():
    from boogu.models import attention_processor, embeddings
    from boogu.models.transformers import rope

    for embedder in (
        rope.BooguImageRotaryPosEmbed,
        rope.BooguImageDoubleStreamRotaryPosEmbed,
    ):
        embedder.forward = rope_forward_on_cpu(embedder.forward)

    apply_rotary = embeddings.apply_rotary_emb

    def rotate(states, frequencies, use_real=True, use_real_unbind_dim=-1):
        if use_real:
            return apply_rotary(states, frequencies, use_real, use_real_unbind_dim)
        rotated = apply_rotary(
            states.cpu(), frequencies.cpu(), False, use_real_unbind_dim
        )
        return rotated.to(states.device)

    embeddings.apply_rotary_emb = attention_processor.apply_rotary_emb = rotate
