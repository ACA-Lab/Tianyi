"""Generate images with Chilled Remix v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.chilled_remix.infer", run_name="__main__")
