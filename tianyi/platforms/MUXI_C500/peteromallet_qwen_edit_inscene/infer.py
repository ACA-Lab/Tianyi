"""Run Qwen Image Edit InScene on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.peteromallet_qwen_edit_inscene.infer",
        run_name="__main__",
        alter_sys=True,
    )
