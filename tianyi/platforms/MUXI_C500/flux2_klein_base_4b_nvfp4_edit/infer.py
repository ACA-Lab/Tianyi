"""Run the FLUX.2 Klein Base 4B NVFP4 editing workflow on MetaX C500."""

from tianyi.models.flux2_klein_base_4b_nvfp4_edit.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
        )
    )
