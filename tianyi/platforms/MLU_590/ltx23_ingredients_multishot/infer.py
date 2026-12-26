"""Generate two-shot LTX Ingredients video on MLU590."""

from pathlib import Path

from tianyi.models.ltx23_ingredients_multishot.infer import pad_reference
from tianyi.platforms.MLU_590.comfy_ltx import run

if __name__ == "__main__":
    model = (
        Path(__file__).resolve().parents[3] / "models" / "ltx23_ingredients_multishot"
    )
    run(model, __doc__, image_node="24", prepare_image=pad_reference)
