"""Generate images with QuantStack Qwen-Image Q6_K on MetaX C500."""

from tianyi.models.quantstack_qwen_image_q6_k.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--reserve-vram",
            "8",
            "--disable-smart-memory",
            "--disable-dynamic-vram",
        )
    )
