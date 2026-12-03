"""Build Qwen image pipelines with the original Quanto INT8 component policy."""

import torch
from diffusers import QwenImageTransformer2DModel
from optimum.quanto import freeze, qint8, quantize
from transformers import Qwen2_5_VLForConditionalGeneration


def load_pipeline(base, pipeline_class):
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, subfolder="text_encoder", **options
    )
    quantize(encoder, weights=qint8)
    freeze(encoder)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        base, subfolder="transformer", **options
    )
    quantize(transformer, weights=qint8, exclude=["proj_out"])
    freeze(transformer)
    return pipeline_class.from_pretrained(
        base, text_encoder=encoder, transformer=transformer, **options
    )
