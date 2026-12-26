"""Upscale images with ClearRealityV1 on MetaX C500."""

from tianyi.models.clearreality_v1.infer import load_model
from tianyi.models.spandrel_sr import upscale
from tianyi.models.sr_cli import main

if __name__ == "__main__":
    main(load_model, upscale, __doc__)
