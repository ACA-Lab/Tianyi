"""Generate video with the Scaled LTXV workflow on MetaX C500."""

from tianyi.models.scaled_ltxv_fp16.infer import main

if __name__ == "__main__":
    main(
        ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--disable-dynamic-vram",
            "--bf16-unet",
            "--bf16-vae",
        ),
    )
