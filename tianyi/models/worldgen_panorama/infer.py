"""Generate the WorldGen panorama from a text prompt."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def format_prompt(prompt):
    return f"{prompt}, WorldGen"


def generate(pipe, prompt, *, seed, **sampling):
    return generate_image(pipe, format_prompt(prompt), seed=seed, **sampling)


if __name__ == "__main__":
    from tianyi.models.diffusion_lora import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
