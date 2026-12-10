"""Generate SPARK Chroma Preview images on MetaX C500."""

from tianyi.models.spark_chroma_preview.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
