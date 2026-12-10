"""Generate images with Boogu Image 0.1 Base on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import install_complex_rotary, prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/boogu_image_01_base/config.json"


def swiglu(gate, value):
    # The native FlashAttention kernel rounds once, after multiplying both inputs.
    gate_fp32 = gate.float()
    output = (gate_fp32 * value.float()) / (1 + torch.exp(-gate_fp32))
    return output.to(gate.dtype)


def install_operators():
    from boogu.models.transformers import block_lumina2
    from boogu.pipelines.boogu import pipeline_boogu

    block_lumina2.swiglu = swiglu
    install_complex_rotary()
    return pipeline_boogu.BooguImagePipeline


def load_pipeline(config):
    prepare_runtime()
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
