"""Animate a reference image with Wan2.1 FLF2V Q3_K_S on MetaX C500."""

from tianyi.models.wan21_flf2v_q3_k_s.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
