"""Generate a four-step Wan2.1 video with LightX2V on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.wan_step_distill import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.wan_distilled_lightx2v import generate

    models = Path(__file__).resolve().parents[3] / "models"
    generate(models / "wan21_t2v_lightx2v_distill/config.json")
