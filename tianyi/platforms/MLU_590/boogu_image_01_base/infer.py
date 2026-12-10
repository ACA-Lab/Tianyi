"""Generate images with Boogu Image 0.1 Base on MLU590."""

import os
import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/boogu_image_01_base/config.json"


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


def swiglu(gate, value):
    # The native FlashAttention kernel rounds once, after multiplying both inputs.
    gate_fp32 = gate.float()
    output = (gate_fp32 * value.float()) / (1 + torch.exp(-gate_fp32))
    return output.to(gate.dtype)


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


def install_operators():
    from boogu.models import attention_processor, embeddings
    from boogu.models.transformers import block_lumina2, rope, transformer_boogu
    from boogu.pipelines.boogu import pipeline_boogu
    from boogu.utils.validator_utils import get_device_validator

    transformer_boogu.RMSNorm = block_lumina2.RMSNorm = RMSNorm
    block_lumina2.swiglu = swiglu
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

    def validate_device(additional_types=None):
        return get_device_validator([*(additional_types or ()), "mlu", "mlu:0"])

    embeddings.apply_rotary_emb = attention_processor.apply_rotary_emb = rotate
    pipeline_boogu.get_device_validator = validate_device
    return pipeline_boogu.BooguImagePipeline


def load_pipeline(config):
    from boogu.utils import import_utils

    os.environ["device"] = "mlu:0"
    sys.modules.setdefault("torchao", None)
    import_utils._flash_attn_available = False
    torch.mlu.set_device(0)
    set_precision()

    pipeline_class = install_operators()
    from tianyi.models.boogu_image import load_pipeline as load_checkpoint

    return load_checkpoint(
        config, pipeline_class=pipeline_class, prompt_list=False, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
