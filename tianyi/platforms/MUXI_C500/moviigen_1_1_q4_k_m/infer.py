"""Generate MoviiGen1.1 Q4_K_M clips on MetaX C500."""

from tianyi.models.moviigen_1_1_q4_k_m.infer import main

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
