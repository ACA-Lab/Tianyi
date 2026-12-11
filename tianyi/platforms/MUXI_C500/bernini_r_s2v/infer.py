"""Generate a speech-driven Bernini-R video on MetaX C500."""

from tianyi.models.bernini_r_s2v.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-WanBerniniS2V_v2",
        ),
        ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg",
    )
