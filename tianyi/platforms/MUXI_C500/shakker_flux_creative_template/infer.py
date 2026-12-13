"""Generate four photos around a central cartoon with Shakker FLUX on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.shakker_flux_antiblur.infer import load_pipeline


def generate(pipe, prompt, **kwargs):
    prompt = (
        f"{prompt}. The background is 4 real photos, and in the middle "
        "is a cartoon picture summarizing the real photos."
    )
    return generate_image(pipe, prompt, **kwargs)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
