"""Run FireRed Image Edit 1.1 GGUF image editing on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.firered_image_edit_1_1_gguf.infer",
        run_name="__main__",
        alter_sys=True,
    )
