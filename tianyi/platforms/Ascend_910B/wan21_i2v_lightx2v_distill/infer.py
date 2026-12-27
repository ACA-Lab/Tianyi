"""Generate Wan2.1 I2V clips with LightX2V's four-step DMD2 scheduler."""

from pathlib import Path

from tianyi.models.wan_distilled_lightx2v import generate
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    generate(
        Path(__file__).resolve().parents[3]
        / "models/wan21_i2v_lightx2v_distill/config.json",
        sampling_overrides={"rope_type": "torch_real_rope", "modulate_type": "torch"},
    )
