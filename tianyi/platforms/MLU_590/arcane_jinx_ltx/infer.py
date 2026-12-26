"""Generate a clip with Arcane Jinx LTX-2.3 on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ltx23_style import generate

MODEL = Path(__file__).resolve().parents[3] / "models/arcane_jinx_ltx"

if __name__ == "__main__":
    generate(MODEL, __doc__, encode=None, nodes=Path(__file__).with_name("nodes.py"))
