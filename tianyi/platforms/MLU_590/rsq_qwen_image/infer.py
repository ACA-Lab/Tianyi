"""Generate images with the RSQ Qwen-Image adapter on MLU590."""

from inspect import signature
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/rsq_qwen_image/config.json"


def load_pipeline(config):
    from diffusers.models.transformers.transformer_qwenimage import (
        QwenImageTransformerBlock,
    )

    from tianyi.models.qwen_image_lora import build_pipeline

    native_forward = QwenImageTransformerBlock.forward
    import diffusers_mlu  # noqa: F401

    if "modulate_index" not in signature(QwenImageTransformerBlock.forward).parameters:
        QwenImageTransformerBlock.forward = native_forward

    torch.set_num_threads(8)
    set_precision()
    pipe = build_pipeline(config)
    pipe.enable_group_offload(
        onload_device=torch.device("mlu:0"),
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        non_blocking=True,
        use_stream=True,
        record_stream=False,
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
