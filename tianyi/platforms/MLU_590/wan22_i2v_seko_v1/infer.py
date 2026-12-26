"""Generate Wan2.2 I2V Seko V1 video on MLU590."""

from pathlib import Path

from tianyi.models.wan_distilled_lightx2v import generate

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    generate(
        models / "wan22_i2v_seko_v1" / "config.json",
        rms_norm_type="sgl-kernel",
        rope_type="torch_real_rope",
    )
