"""Animate a reference image with the repaired Wan2.1 VACE 1.3B on MetaX C500."""

from tianyi.models.wan21_vace_1_3b_q4_k_m_repaired.infer import main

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
