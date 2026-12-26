"""Animate an image to the reference beat with the fal LTX-2.3 v2 LoRA."""

from pathlib import Path

from tianyi.models.fal_ltx_audio_reactive.infer import audio_prompt
from tianyi.platforms.MLU_590.comfy_ltx import run

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "fal_ltx_audio_reactive"
    run(
        model,
        __doc__,
        image_node="30",
        format_prompt=audio_prompt,
        config_overrides={"weight_budget_mib": [26691.11, 26637.1]},
    )
