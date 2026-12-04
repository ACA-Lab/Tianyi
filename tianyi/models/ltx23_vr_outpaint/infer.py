"""Generate a text-conditioned video with the LTX 2.3 VR-Outpaint adapter."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(Path(__file__).resolve().parent, "5", __doc__)
