"""Generate a clip with LTX-2.3 Product Commercial on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ltx23_style import generate

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_product_commercial"

if __name__ == "__main__":
    generate(MODEL, __doc__, encode=None, nodes=Path(__file__).with_name("nodes.py"))
