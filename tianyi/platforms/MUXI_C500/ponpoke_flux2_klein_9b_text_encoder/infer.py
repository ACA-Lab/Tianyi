"""Run FLUX.2-klein-9B with the Ponpoke text encoder on MetaX C500."""

from pathlib import Path

from tianyi.models.ponpoke_flux2_klein_9b_text_encoder import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
