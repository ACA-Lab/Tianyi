"""Animate a reference image with LTX 2.3 on MetaX C500."""

from tianyi.models.ltx23_image_to_video.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "8",
            "--disable-dynamic-vram",
        ),
    )
