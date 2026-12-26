"""Generate SDXL images from DexiNed soft edges on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.sdxl_controlnet import generate_from_map


def load_controlnet(config):
    configure()
    from tianyi.models.sdxl_dexined_controlnet.infer import load_controlnet as load

    return load(config, device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/sdxl_dexined_controlnet/config.json"
    )
    run_cli(load_controlnet, generate_from_map, config, __doc__)
