"""Generate an image with the SoftServe Anime LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, *, prompt_suffix, **sampling):
    return generate_image(pipe, prompt + prompt_suffix, **sampling)


if __name__ == "__main__":
    from tianyi.models.diffusion_lora import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
