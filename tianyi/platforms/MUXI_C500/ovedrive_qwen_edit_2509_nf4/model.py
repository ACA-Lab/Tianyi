"""Decode the packed Ovedrive weights on CPU before BF16 inference on C500."""

from inspect import unwrap

import torch
from bitsandbytes.backends.default import ops
from diffusers import DiffusionPipeline
from diffusers.quantizers.bitsandbytes.bnb_quantizer import BnB4BitDiffusersQuantizer
from diffusers.quantizers.bitsandbytes.utils import dequantize_and_replace
from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer


def dequantize_transformer(quantizer, model):
    return dequantize_and_replace(
        model,
        quantizer.modules_to_not_convert,
        quantization_config=quantizer.quantization_config,
    )


def load_pipeline(config):
    torch.set_num_threads(6)
    # The MACA runtime uses the eager CPU kernels for both nested NF4 scales and weights.
    ops._dequantize_blockwise_compute = unwrap(ops._dequantize_blockwise_compute)
    ops._dequantize_4bit_compute = unwrap(ops._dequantize_4bit_compute)
    for quantizer in (BnB4BitDiffusersQuantizer, Bnb4BitHfQuantizer):
        quantizer.validate_environment = lambda self, *args, **kwargs: None
        quantizer.update_device_map = lambda self, device_map: device_map or {"": "cpu"}
    BnB4BitDiffusersQuantizer._dequantize = dequantize_transformer

    pipe = DiffusionPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.transformer.dequantize()
    pipe.text_encoder.dequantize()
    pipe.enable_model_cpu_offload()
    return pipe
