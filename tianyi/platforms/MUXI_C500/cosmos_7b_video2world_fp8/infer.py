"""Generate a video with Cosmos 7B Video2World FP8 on MetaX C500."""

from tianyi.models.cosmos_7b_video2world_fp8.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
