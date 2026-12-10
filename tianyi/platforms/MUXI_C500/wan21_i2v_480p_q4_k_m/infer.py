"""Animate an image with Wan2.1 I2V 480p Q4_K_M on MetaX C500."""

from tianyi.models.wan21_i2v_480p_q4_k_m.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
