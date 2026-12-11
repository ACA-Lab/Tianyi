"""Generate images with Unsloth Z-Image-Turbo Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.z_image_gguf import load_pipeline

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/unsloth_z_image_turbo_q4_k_m/config.json"
    )
    run_cli(
        load_pipeline, config, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
