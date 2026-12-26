"""Generate text-conditioned FakeVace2.2 videos on MetaX C500."""

from tianyi.models.fakevace_22.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
