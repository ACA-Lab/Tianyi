"""Quantize FastMochi on CPU and cache the BF16 tensors consumed by C500."""

import json
from inspect import unwrap
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from bitsandbytes.backends.default import ops
from diffusers import BitsAndBytesConfig, MochiTransformer3DModel
from diffusers.configuration_utils import FrozenDict
from diffusers.quantizers.bitsandbytes.bnb_quantizer import BnB4BitDiffusersQuantizer
from huggingface_hub import snapshot_download

from tianyi.platforms.MUXI_C500.fastmochi_nf4.infer import CONFIG, transformer_path
from tianyi.platforms.MUXI_C500.ovedrive_qwen_edit_2509_nf4.model import (
    dequantize_transformer,
)


def prepare():
    checkpoint = json.loads(CONFIG.read_text())["checkpoint"]
    target = transformer_path(checkpoint)
    if target.is_dir():
        return

    # Diffusers normally moves NF4 tensors to CUDA before decoding them.
    ops._dequantize_4bit_compute = unwrap(ops._dequantize_4bit_compute)
    BnB4BitDiffusersQuantizer.validate_environment = lambda self, *args, **kwargs: None
    BnB4BitDiffusersQuantizer._dequantize = dequantize_transformer
    transformer = MochiTransformer3DModel.from_pretrained(
        snapshot_download(**checkpoint),
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": "cpu"},
    )
    transformer.dequantize()
    config = dict(transformer.config)
    config.pop("quantization_config", None)
    transformer._internal_dict = FrozenDict(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        transformer.save_pretrained(directory, max_shard_size="4GB")
        Path(directory).rename(target)


if __name__ == "__main__":
    prepare()
