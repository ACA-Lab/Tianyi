"""Outpaint a single photo into a 360-degree panorama with FLUX.2 Klein Base 4B."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    from tianyi.models.flux2_klein.model import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    from .encoder import use_bf16_reductions

    use_cpu_positions()
    pipe = load_klein(config, offload_device="mlu:0")
    use_bf16_reductions(pipe.text_encoder)
    return pipe, config["projection"], config["prompt_prefix"]


if __name__ == "__main__":
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.klein_360_erp_outpaint import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
