"""Generate video with Wan14B T2V FusioniX FP16 on MetaX C500."""

import os

from tianyi.models.wan14b_t2v_fusionix_fp16.infer import main

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/imageio-ffmpeg-0.4.9/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2"
    )
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
