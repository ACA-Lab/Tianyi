"""Upscale RGB photographs with RealWebPhoto v4 DAT2 on MetaX C500."""

from spandrel import ModelLoader

from tianyi.models.realwebphoto_dat2_x4.infer import download_model
from tianyi.models.sr_cli import main
from tianyi.platforms.MUXI_C500.spandrel_sr import upscale


def load_model():
    checkpoint = download_model("4xRealWebPhoto_v4_dat2.safetensors")
    return ModelLoader().load_from_file(checkpoint).eval().to("cuda")


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
