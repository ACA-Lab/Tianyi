"""Edit an image with dx8152's Qwen-Image-Edit-2509-Fusion on MetaX C500."""

import os

from tianyi.models.qwen_image_edit_2509_fusion.infer import main

if __name__ == "__main__":
    os.environ.setdefault("TMPDIR", "/outputs")
    main(
        server_args=(
            "--fp8_e4m3fn-unet",
            "--disable-all-custom-nodes",
            "--database-url",
            "sqlite:///:memory:",
        )
    )
