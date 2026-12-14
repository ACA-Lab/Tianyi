"""Generate images with the White Background LoRA."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **kwargs):
    return generate_image(pipe, prompt + ", in the middle, white background", **kwargs)


if __name__ == "__main__":
    from tianyi.models.flux_lora_fp16 import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
