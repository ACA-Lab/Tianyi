"""Upscale images with UltraSharpV2 on MetaX C500."""

from tianyi.models.sr_cli import main
from tianyi.models.ultrasharp_v2.infer import load_model as load_a100_model
from tianyi.platforms.MUXI_C500.spandrel_sr import upscale


def load_model():
    return load_a100_model(raw_network=False)


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
