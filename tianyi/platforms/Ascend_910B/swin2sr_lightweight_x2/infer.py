from pathlib import Path

from tianyi.models import swin2sr
from tianyi.models.swin2sr import upscale as upscale
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    config = Path(swin2sr.__file__).parent / "swin2sr_lightweight_x2" / "config.json"
    return swin2sr.load(config, device="npu:0")


if __name__ == "__main__":
    swin2sr.main(load_model)
