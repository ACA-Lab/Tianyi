"""Generate images with the Shakker FLUX Logo Design LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

from diffusers.models.transformers import transformer_flux

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.shakker_flux_antiblur.infer import load_pipeline
from tianyi.platforms.MUXI_C500.shuttle_3_diffusion.infer import joint_attention


def generate(pipe, prompt, **sampling):
    prompt = f"wablogo, logo, Minimalist, {prompt}"
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    with patch.object(transformer_flux, "dispatch_attention_fn", joint_attention):
        run_cli(
            load_pipeline,
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
