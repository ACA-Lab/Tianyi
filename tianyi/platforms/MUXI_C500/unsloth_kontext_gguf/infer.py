"""Run Unsloth FLUX.1 Kontext Q4_K_M on MetaX C500."""

from tianyi.models.unsloth_kontext_gguf.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        )
    )
