"""Generate synchronized audio and video with Vantage LTX-2.3 Dev Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(Path(__file__).resolve().parent, "4", __doc__)
