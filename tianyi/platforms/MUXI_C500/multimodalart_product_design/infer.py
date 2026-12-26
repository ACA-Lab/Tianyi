"""Generate images with FLUX Product Design on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **kwargs):
    return generate_image(pipe, prompt + " product designed by prdsgn", **kwargs)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
