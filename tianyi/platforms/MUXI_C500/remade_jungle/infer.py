"""Animate a reference image with Remade Jungle on MetaX C500."""

from tianyi.models.remade_jungle.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
        )
    )
