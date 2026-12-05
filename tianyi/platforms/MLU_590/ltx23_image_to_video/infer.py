"""Generate LTX-2.3 Dev clips on MLU590 with the native ComfyUI graph."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_ltx import run

if __name__ == "__main__":
    run(Path(__file__).parent, __doc__, image_node="9100")
