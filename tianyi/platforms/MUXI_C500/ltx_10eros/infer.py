"""Animate an image with the LTX 2.3 10Eros delta adapter on MetaX C500."""

from tianyi.models.ltx_10eros.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
