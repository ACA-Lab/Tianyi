"""Run the LTX-2.3 distilled NVFP4 workflow on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_distilled_nvfp4"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        extra_server_args=("--disable-all-custom-nodes",),
    )
