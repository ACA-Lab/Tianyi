"""Generate a clip with LTX-2.3 Soft Enhance on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ltx23_style import generate

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_soft_enhance"

if __name__ == "__main__":
    generate(MODEL, __doc__)
