"""Run Vantage LTX-2 Dev Q4_K_M with the LTX-2 audio and video connectors on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.vantage_ltx2_dev_q4 import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        server_args=(
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "connectors",
        ),
    )
