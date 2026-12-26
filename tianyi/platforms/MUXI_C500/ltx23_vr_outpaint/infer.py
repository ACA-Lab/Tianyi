"""Generate text-conditioned video with LTX 2.3 VR-Outpaint on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_vr_outpaint"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "decode.py",
        ),
    )
