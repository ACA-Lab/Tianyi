"""Generate images with the Shakker FilmPortrait LoRA."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **sampling):
    prompt = f"{prompt}, filmfotos, film grain, reversal film photography"
    return generate_image(pipe, prompt, **sampling)


def main():
    from tianyi.models.flux_lora_fused import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
