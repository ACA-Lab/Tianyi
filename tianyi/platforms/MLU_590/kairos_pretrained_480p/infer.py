"""Generate 480p videos with Kairos 4B Pretrained on MLU590."""

import sys
from pathlib import Path
from types import ModuleType

ROOT = Path("/opt/tianyi/kairos-pretrained")
CONFIG = (
    Path(__file__).resolve().parents[3] / "models/kairos_pretrained_480p/config.json"
)


def main():
    for package in (
        "transformer_engine",
        "awq_ext",
        "flash_attn_interface",
        "deepspeed",
    ):
        sys.modules[package] = None

    for name in ("kairos.third_party.fla", "kairos.third_party.fla.models"):
        package = ModuleType(name)
        package.__package__ = name
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = package

    import torch

    from tianyi.models.kairos_runtime import run
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32 = True
    run(CONFIG, __doc__, recover_awq=True, warmup=True, root=ROOT, device="mlu")


if __name__ == "__main__":
    main()
