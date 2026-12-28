"""Generate images with HiDream O1 Image FP8 on Ascend 910B."""

import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.unipc import solve_unipc


def load_on_npu(model):
    # Convert FP8 weights on the host before moving them to the 910B.
    model.to(dtype=torch.bfloat16).to("npu:0")


def attention(module, query, key, value, mask, *, scaling, **kwargs):
    # The NPU mask marks positions to exclude.
    blocked = ~mask if mask.dtype == torch.bool else mask < 0
    output = torch_npu.npu_fusion_attention(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        query.size(1),
        "BSND",
        atten_mask=blocked.contiguous(),
        scale=scaling,
        keep_prob=1.0,
    )[0]
    return output, None


def main():
    os.environ["FA_VERSION"] = "auto"
    from models import qwen3_vl_transformers

    from tianyi.models.hidream_o1 import run

    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    config = Path(__file__).resolve().parents[3] / "models/hidream_o1_fp8/config.json"
    with (
        cpu_generator(),
        patch.object(torch.linalg, "solve", solve_unipc),
        patch.object(
            qwen3_vl_transformers, "ALL_ATTENTION_FUNCTIONS", {"sdpa": attention}
        ),
    ):
        run(config, __doc__, device="cpu", fp8_cast=load_on_npu)


if __name__ == "__main__":
    main()
