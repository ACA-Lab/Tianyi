"""Run the ExpressionControl happy LoRA on FLUX.2 Klein 9B with MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import generate
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux2_klein.model import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import (
        use_cpu_positions,
        use_fp32_masked_attention,
    )

    use_cpu_positions()
    pipe = load_klein(config, cpu_threads=4, offload_device="mlu:0")
    use_fp32_masked_attention(pipe)
    return pipe


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/expression_control"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=partial(generate, round_words=False),
        sampling_overrides={"generator_device": "mlu:0"},
    )
