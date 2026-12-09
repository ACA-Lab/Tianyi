"""Generate Zeta-Chroma Base DINO Distance images on MetaX C500."""

from tianyi.models.zeta_chroma_dino_distance.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--database-url",
            "sqlite:////dev/shm/zeta-chroma-comfyui.db",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "pixel_output.py",
        ),
    )
