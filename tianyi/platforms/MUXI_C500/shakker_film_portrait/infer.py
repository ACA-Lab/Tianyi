"""Generate images with the Shakker FilmPortrait LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.shakker_flux_antiblur.infer import load_pipeline


def generate(pipe, prompt, **sampling):
    prompt = f"{prompt}, filmfotos, film grain, reversal film photography"
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
