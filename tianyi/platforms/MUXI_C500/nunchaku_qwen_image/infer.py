"""Generate Qwen-Image images with the Nunchaku INT4 R32 checkpoint on C500."""

import sys
from functools import partial, wraps
from pathlib import Path
from types import ModuleType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_qwen_image import ops

SOURCE = Path("/opt/tianyi/nunchaku-c500")
CONFIG = Path(__file__).resolve().parents[3] / "models/nunchaku_qwen_image/config.json"


class UnavailableCudaOps:
    def __getattr__(self, name):
        raise RuntimeError(
            f"Nunchaku CUDA operation has no C500 implementation: {name}"
        )


def install_backend():
    # Load the vendor modules without running package initializers that import CUDA-only backends.
    for name in (
        "nunchaku",
        "nunchaku.models",
        "nunchaku.models.unets",
        "nunchaku.models.transformers",
        "nunchaku.ops",
        "nunchaku.lora",
        "nunchaku.lora.flux",
    ):
        module = ModuleType(name)
        module.__path__ = [str(SOURCE.joinpath(*name.split(".")))]
        sys.modules[name] = module

    extension = ModuleType("nunchaku._C")
    extension.ops = UnavailableCudaOps()
    sys.modules["nunchaku._C"] = extension

    from nunchaku import utils

    def int4_precision(*args, **kwargs):
        return "int4"

    utils.get_precision = int4_precision

    from nunchaku.lora.flux.packer import NunchakuWeightPacker
    from nunchaku.models import attention
    from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
    from nunchaku.models.transformers.transformer_qwenimage import (
        NunchakuQwenImageTransformer2DModel,
    )

    forward = NunchakuQwenImageTransformer2DModel.forward

    @wraps(forward)
    def forward_with_text_lengths(
        self, hidden_states, encoder_hidden_states, *, txt_seq_lens=None, **kwargs
    ):
        if txt_seq_lens is None:
            txt_seq_lens = [encoder_hidden_states.shape[1]]
        return forward(
            self,
            hidden_states,
            encoder_hidden_states,
            txt_seq_lens=txt_seq_lens,
            **kwargs,
        )

    # Nunchaku 1.0.1's .to() resolves super() from the instance type.
    NunchakuQwenImageTransformer2DModel.forward = forward_with_text_lengths
    SVDQW4A4Linear.forward = ops.svdq_forward
    AWQW4A16Linear.forward = ops.awq_forward
    attention.fused_gelu_mlp = ops.fused_gelu_mlp
    return partial(
        ops.prepare_quantized_layers,
        svdq_linear=SVDQW4A4Linear,
        awq_linear=AWQW4A16Linear,
        packer_class=NunchakuWeightPacker,
    )


def load(config):
    prepare = install_backend()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    from diffusers import QwenImagePipeline

    from tianyi.models.nunchaku_qwen_edit import load_pipeline

    return load_pipeline(
        config,
        pipeline_class=QwenImagePipeline,
        prepare_transformer=prepare,
    )


if __name__ == "__main__":
    run_cli(load, CONFIG, __doc__)
