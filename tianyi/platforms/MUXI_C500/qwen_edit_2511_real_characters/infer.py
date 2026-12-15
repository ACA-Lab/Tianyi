"""Run Qwen Image Edit Anything to Real Characters on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.qwen_edit_2511_real_characters.infer",
        run_name="__main__",
        alter_sys=True,
    )
