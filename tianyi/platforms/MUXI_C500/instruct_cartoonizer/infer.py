"""Edit an image with Instruction-Tuning SD Cartoonizer on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.instruct_cartoonizer.infer", run_name="__main__", alter_sys=True
    )
