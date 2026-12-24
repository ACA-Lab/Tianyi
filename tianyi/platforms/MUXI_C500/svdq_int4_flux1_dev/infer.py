"""Generate images with SVDQuant INT4 FLUX.1-dev on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.transformer import install

if __name__ == "__main__":
    install()
    from tianyi.models.svdq_int4_flux1_dev.infer import load_pipeline

    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
