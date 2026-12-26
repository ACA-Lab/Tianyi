"""Generate image-conditioned videos with Wan 2.2 Bernini FP8 on MetaX C500."""

from tianyi.models.wan22_bernini_fp8.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        )
    )
