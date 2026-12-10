"""Generate Fable 5 vintage-style video on MetaX C500."""

from tianyi.models.fable5_ltx.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
