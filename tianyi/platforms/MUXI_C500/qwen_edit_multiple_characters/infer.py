"""Run Qwen Image Edit Multiple Characters on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.qwen_edit_multiple_characters.infer",
        run_name="__main__",
        alter_sys=True,
    )
