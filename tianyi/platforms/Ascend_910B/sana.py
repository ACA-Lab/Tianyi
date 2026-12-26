import os
from pathlib import Path

from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name):
    os.environ["DISABLE_XFORMERS"] = "1"
    from tianyi.models.sana_native import run

    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run(config, "Generate images with SANA-1600M.", device="npu:0")
