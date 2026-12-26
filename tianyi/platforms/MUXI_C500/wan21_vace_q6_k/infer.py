"""Generate Wan2.1 VACE 14B Q6_K clips on MetaX C500."""

from tianyi.models.wan21_vace_q6_k.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
        ),
    )
