"""Edit a character illustration with FLUX.2 Klein on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    import peft.tuners.lora.model as lora

    from tianyi.models.klein_real_characters.infer import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import (
        use_cpu_positions,
        use_fp32_masked_attention,
    )

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    use_cpu_positions()
    pipe = load_klein(config, offload_device="mlu:0")
    use_fp32_masked_attention(pipe)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.klein_real_characters.infer import edit

    config = (
        Path(__file__).resolve().parents[3] / "models/klein_real_characters/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
