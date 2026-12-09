"""Generate Wan2.2 T2V A14B Q3_K_S clips on MetaX C500."""

import os

from tianyi.models.wan22_t2v_a14b_q3_k_s.infer import main

if __name__ == "__main__":
    os.environ["LD_LIBRARY_PATH"] += (
        ":/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    )
    main(
        ffmpeg="/opt/maca/ffmpeg/bin/ffmpeg",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
