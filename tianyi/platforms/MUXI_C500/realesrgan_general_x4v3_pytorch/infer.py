"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.realesrgan_general_x4v3_pytorch.infer",
        run_name="__main__",
        alter_sys=True,
    )
