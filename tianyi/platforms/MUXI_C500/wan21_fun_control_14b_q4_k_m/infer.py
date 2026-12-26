"""Generate a video with Wan2.1 Fun Control 14B Q4_K_M on MetaX C500."""

from tianyi.models.wan21_fun_control_14b_q4_k_m.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        )
    )
