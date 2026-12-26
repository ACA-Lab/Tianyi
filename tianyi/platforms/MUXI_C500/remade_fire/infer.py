"""Generate video with Remade Fire on MetaX C500."""

from pathlib import Path

from tianyi.models.remade_wan_t2v import run_adapter

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/remade_fire"

if __name__ == "__main__":
    run_adapter(MODEL_DIR, __doc__)
