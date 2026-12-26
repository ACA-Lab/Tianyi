"""Animate a reference image with Remade Electrify on MetaX C500."""

from tianyi.models.remade_electrify.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        )
    )
