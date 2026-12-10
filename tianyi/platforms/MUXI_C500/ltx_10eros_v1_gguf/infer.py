"""Animate an image with LTX 2.3 10Eros v1 GGUF on MetaX C500."""

from tianyi.models.ltx_10eros_v1_gguf.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
        ),
    )
