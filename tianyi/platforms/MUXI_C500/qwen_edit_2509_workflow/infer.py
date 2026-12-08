"""Edit an image with the Qwen Edit 2509 workflow on MetaX C500."""

from runpy import run_module

from comfy.cli_args import args

if __name__ == "__main__":
    args.reserve_vram = 12
    run_module(
        "tianyi.models.qwen_edit_2509_workflow.infer",
        run_name="__main__",
        alter_sys=True,
    )
