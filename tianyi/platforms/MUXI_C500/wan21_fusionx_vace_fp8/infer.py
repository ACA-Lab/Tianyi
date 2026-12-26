"""Animate a reference image with Wan2.1 FusionX VACE FP8 on MetaX C500."""

from tianyi.models.wan21_fusionx_vace_fp8.infer import main

if __name__ == "__main__":
    main(
        [
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
        ]
    )
