"""Generate with the four-step PCM adapter for SDXL on MetaX C500."""

from pathlib import Path

from tianyi.models.pcm_sdxl_normalcfg_4step import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
