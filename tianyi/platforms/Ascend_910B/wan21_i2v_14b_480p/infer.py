from pathlib import Path

from tianyi.models.wan_image_to_video import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/wan21_i2v_14b_480p/config.json"
    )
    run_cli(config, "Wan2.1 I2V 14B 480p", device="npu:0")
