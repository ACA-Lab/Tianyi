"""Generate audio and video with LTX 2.3 Dev FP8 on MetaX C500."""

from tianyi.models.ltx23_dev_fp8.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
