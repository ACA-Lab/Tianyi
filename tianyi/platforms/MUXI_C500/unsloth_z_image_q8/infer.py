"""Generate images with Unsloth Z-Image Q8_0 on MetaX C500."""

from tianyi.models.unsloth_z_image_q8.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-cuda-malloc",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--database-url",
            "sqlite:////dev/shm/z-image-q8-comfyui.db",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
