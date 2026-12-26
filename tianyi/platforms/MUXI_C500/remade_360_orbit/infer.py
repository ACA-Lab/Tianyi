"""Animate a reference image with Remade 360 Orbit on MetaX C500."""

from pathlib import Path

from tianyi.models.remade_wan_i2v import run_adapter

MODEL = Path(__file__).resolve().parents[3] / "models/remade_360_orbit"

if __name__ == "__main__":
    run_adapter(
        MODEL,
        __doc__,
        server_args=[
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "12",
            "--disable-all-custom-nodes",
        ],
    )
