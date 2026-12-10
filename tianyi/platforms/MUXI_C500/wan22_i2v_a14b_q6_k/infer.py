"""Generate Wan2.2 I2V A14B Q6_K videos on MetaX C500."""

from tianyi.models.wan22_i2v_a14b_q6_k.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "--fp16-unet",
            "--bf16-vae",
        ),
    )
