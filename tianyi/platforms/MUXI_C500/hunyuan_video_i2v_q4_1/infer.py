"""Generate HunyuanVideo I2V Q4_1 videos on MetaX C500."""

from tianyi.models.hunyuan_video_i2v_q4_1.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
