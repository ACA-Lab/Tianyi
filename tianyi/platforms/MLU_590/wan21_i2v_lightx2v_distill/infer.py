"""Animate a photo with the rank-64 LightX2V adapter for Wan2.1 I2V."""

from pathlib import Path

from tianyi.platforms.MLU_590.wan_step_distill import prepare_runtime

if __name__ == "__main__":
    prepare_runtime(positive_zero=True)
    from tianyi.models.wan_distilled_lightx2v import generate

    models = Path(__file__).resolve().parents[3] / "models"
    generate(
        models / "wan21_i2v_lightx2v_distill/config.json",
        rms_norm_type="sgl-kernel",
        rope_type="torch_real_rope",
    )
