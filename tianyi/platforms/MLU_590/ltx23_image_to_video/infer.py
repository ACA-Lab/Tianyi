"""Generate LTX-2.3 Dev clips on MLU590 with the native ComfyUI graph."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_ltx import run

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "ltx23_image_to_video"
    run(
        model,
        __doc__,
        image_node="9100",
        config_overrides={"weight_budget_mib": [25983.01, 25927.0]},
    )
