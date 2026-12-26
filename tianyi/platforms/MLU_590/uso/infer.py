"""Run USO on MLU590 with the shared FLUX weights and sampling settings."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.uso import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision()
    return infer.load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
