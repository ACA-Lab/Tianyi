"""Run the Fluffy Kontext workflow on MetaX C500."""

from tianyi.models.fluffy_kontext_lora.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
        )
    )
