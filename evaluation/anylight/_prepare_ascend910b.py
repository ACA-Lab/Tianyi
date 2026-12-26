"""Recreate HY3D-Bench material previews when frozen pairs are unavailable."""

import sys
from pathlib import Path

from diffusers import QwenImageEditPlusPipeline

from evaluation.anylight._benchmark import prepare
from tianyi.models.anylight.infer import create_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.qwen_edit import real_rope


def load_preview(config):
    use_fp32()
    pipe = create_pipeline(config, QwenImageEditPlusPipeline)
    pipe.enable_model_cpu_offload(device="npu:0")
    return pipe


if __name__ == "__main__":
    with real_rope():
        prepare(int(sys.argv[1]), Path("/outputs"), preview_loader=load_preview)
