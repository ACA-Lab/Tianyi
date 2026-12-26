"""Generate SD 1.5 QR art on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure


def main():
    configure()
    from tianyi.models.qrcode_controlnet_sd15.infer import generate, load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/qrcode_controlnet_sd15/config.json"
    )
    run_cli(partial(load_pipeline, offload_device="mlu:0"), generate, config, __doc__)


if __name__ == "__main__":
    main()
