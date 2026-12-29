"""Run Wan2.2 I2V with LightX2V's distilled high- and low-noise experts."""

from pathlib import Path

from tianyi.models.wan22_i2v_moe_distill_lightx2v import infer
from tianyi.models.wan_distilled_lightx2v import generate
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    generate(
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_video,
        sampling_overrides={"rope_type": "torch_real_rope", "modulate_type": "torch"},
    )
