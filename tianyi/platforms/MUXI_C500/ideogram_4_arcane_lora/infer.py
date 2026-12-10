"""Generate images with Ideogram 4 Arcane Style LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.ideogram4_native import run_cli
from tianyi.models.ideogram_4_arcane_lora.infer import configure

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ideogram_4_arcane_lora"

if __name__ == "__main__":
    run_cli(MODEL_DIR / "config.json", __doc__, configure)
