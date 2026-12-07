"""Generate from PiDiNet sketches with the SDXL T2I-Adapter on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.t2i_adapter_pidinet_sdxl.infer import generate, load_components
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/t2i_adapter_pidinet_sdxl/config.json"
)


def load(config):
    set_precision()
    return load_components(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load, generate, CONFIG, __doc__)
