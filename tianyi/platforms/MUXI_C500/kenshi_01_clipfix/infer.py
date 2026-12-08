"""Generate Kenshi 01 ClipFix images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.kenshi_01_clipfix.infer", run_name="__main__", alter_sys=True
    )
