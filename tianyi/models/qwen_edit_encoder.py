"""Load Qwen's 2.5-VL text encoder with its nested config on Transformers 4.51."""

import torch
from transformers import (
    AutoConfig,
    PretrainedConfig,
    Qwen2_5_VLForConditionalGeneration,
)


def load_encoder(source, **source_options):
    config = AutoConfig.from_pretrained(source, **source_options)
    config.text_config = PretrainedConfig.from_dict(config.text_config)
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        source, config=config, torch_dtype=torch.bfloat16, **source_options
    )
