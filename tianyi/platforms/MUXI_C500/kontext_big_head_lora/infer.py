"""Run Kontext Big Head LoRA on MetaX C500."""

from tianyi.models.kontext_big_head_lora.infer import main

if __name__ == "__main__":
    main(
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--disable-dynamic-vram",
            "--reserve-vram",
            "3",
        )
    )
