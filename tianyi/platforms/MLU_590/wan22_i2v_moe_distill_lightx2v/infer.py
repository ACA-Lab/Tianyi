"""Animate an image with the distilled Wan2.2 experts on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.wan_step_distill import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.wan22_i2v_moe_distill_lightx2v.infer import write_video
    from tianyi.models.wan_distilled_lightx2v import generate

    models = Path(__file__).resolve().parents[3] / "models"
    generate(
        models / "wan22_i2v_moe_distill_lightx2v/config.json",
        save_video=write_video,
        rms_norm_type="sgl-kernel",
        rope_type="torch_real_rope",
    )
