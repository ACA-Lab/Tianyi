"""Generate images with Z-Image Q4_K_S on MetaX C500."""

from tianyi.models.jayn7_z_image_q4_k_s.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--database-url",
            "sqlite:////dev/shm/jayn7-z-image-comfyui.db",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
