"""Generate text-conditioned video with FastMochi NF4 on MLU590."""

import sys
import warnings
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import run_cli


def load_nf4_transformer(checkpoint):
    import bitsandbytes as bnb
    import torch
    from bitsandbytes.backends.default import ops
    from diffusers import BitsAndBytesConfig, MochiTransformer3DModel
    from diffusers.configuration_utils import FrozenDict
    from diffusers.quantizers.bitsandbytes.bnb_quantizer import (
        BnB4BitDiffusersQuantizer,
    )
    from diffusers.quantizers.bitsandbytes.utils import dequantize_and_replace

    def validate_environment(self, *args, **kwargs):
        # This load and dequantization use the bitsandbytes CPU backend.
        pass

    def update_device_map(self, device_map):
        return device_map or {"": "cpu"}

    def dequantize(self, model):
        return dequantize_and_replace(
            model,
            self.modules_to_not_convert,
            quantization_config=self.quantization_config,
        )

    quantizer = BnB4BitDiffusersQuantizer
    overrides = (
        (
            ops,
            "_dequantize_blockwise_compute",
            ops._dequantize_blockwise_compute.__wrapped__,
        ),
        (ops, "_dequantize_4bit_compute", ops._dequantize_4bit_compute.__wrapped__),
        (quantizer, "validate_environment", validate_environment),
        (quantizer, "update_device_map", update_device_map),
        (quantizer, "_dequantize", dequantize),
    )
    originals = [(owner, name, getattr(owner, name)) for owner, name, _ in overrides]
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    try:
        for owner, name, value in overrides:
            setattr(owner, name, value)
        transformer = MochiTransformer3DModel.from_pretrained(
            checkpoint,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            quantization_config=quantization,
            device_map={"": "cpu"},
            local_files_only=True,
        )
        quantized = [
            name
            for name, module in transformer.named_modules()
            if isinstance(module, bnb.nn.Linear4bit)
        ]
        transformer.dequantize()
    finally:
        for owner, name, value in originals:
            setattr(owner, name, value)

    # Reload the materialized matrices as a plain BF16 transformer.
    config = dict(transformer.config)
    config.pop("quantization_config")
    transformer._internal_dict = FrozenDict(config)
    with TemporaryDirectory(dir=Path(checkpoint).resolve()) as output:
        transformer.save_pretrained(
            output, safe_serialization=True, max_shard_size="4GB"
        )
        del transformer
        transformer = MochiTransformer3DModel.from_pretrained(
            output, torch_dtype=torch.bfloat16, local_files_only=True
        )
    for name in quantized:
        transformer.get_submodule(name).weight.requires_grad_(False)
    return transformer


def load_pipeline(config):
    import torch
    from diffusers import MochiPipeline
    from huggingface_hub import snapshot_download

    checkpoint = snapshot_download(**config["checkpoint"])
    transformer = load_nf4_transformer(checkpoint)
    pipe = MochiPipeline.from_pretrained(
        checkpoint,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.vae.enable_tiling()
    return pipe


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/fastmochi_nf4/config.json"
    run_cli(
        load_pipeline,
        config,
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=nullcontext,
    )


if __name__ == "__main__":
    main()
