"""Run the Klein 9B Mannequin workflow on MetaX C500."""

from tianyi.models.flux2_klein_9b_mannequin.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
        )
    )
