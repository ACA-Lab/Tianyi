"""Generate a Wan2.2 TI2V 5B Turbo Q3_K_L video on MetaX C500."""

from tianyi.models.wan22_ti2v_5b_turbo_q3_k_l.infer import main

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
