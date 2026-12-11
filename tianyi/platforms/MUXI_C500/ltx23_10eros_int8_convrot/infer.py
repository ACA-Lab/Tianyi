"""Animate an image with 10Eros v1.4 INT8 ConvRot on MetaX C500."""

from tianyi.models.ltx23_10eros_int8_convrot.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-INT8-Fast",
            "Lightricks_ComfyUI_LTXVideo",
        ),
    )
