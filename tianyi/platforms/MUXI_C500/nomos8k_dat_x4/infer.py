"""Upscale RGB images with 4xNomos8kDAT on MetaX C500."""

from spandrel import ModelLoader

from tianyi.models.nomos8k_dat_x4.infer import download_model
from tianyi.models.sr_cli import main
from tianyi.platforms.MUXI_C500.spandrel_sr import upscale


def load_model():
    return ModelLoader().load_from_file(download_model()).eval().to("cuda")


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
