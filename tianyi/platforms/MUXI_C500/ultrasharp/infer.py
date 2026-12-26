"""Upscale images with UltraSharp on MetaX C500."""

from tianyi.models.spandrel_sr import upscale
from tianyi.models.sr_cli import main
from tianyi.models.ultrasharp.infer import load_model

if __name__ == "__main__":
    main(load_model, upscale, __doc__)
