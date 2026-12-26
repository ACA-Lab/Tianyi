"""Edit an image with FLUX.2 Klein 9B FP8 on MetaX C500."""

from tianyi.models.flux2_klein_9b_fp8_edit.infer import main

if __name__ == "__main__":
    main(
        server_args=(
            "--disable-all-custom-nodes",
            "--reserve-vram",
            "4",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
        )
    )
