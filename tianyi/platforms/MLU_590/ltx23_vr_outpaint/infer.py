"""Generate text-conditioned video with the LTX 2.3 VR-Outpaint LoRA on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent, "5", __doc__, prepare_adapter=headless_server
    )
