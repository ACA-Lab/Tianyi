"""Upscale images with AnimeSharp 4× on MetaX C500."""

from tianyi.models.animesharp_x4.infer import load_model
from tianyi.models.sr_cli import main
from tianyi.platforms.MUXI_C500.spandrel_sr import upscale

if __name__ == "__main__":
    main(load_model, upscale, __doc__)
