"""Edit a reference image with FLUX.2 Klein 9B Consistency LoRA on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.flux2_klein_native import run_native_edit

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_native_edit(models / "klein_9b_consistency_lora/config.json", __doc__)
