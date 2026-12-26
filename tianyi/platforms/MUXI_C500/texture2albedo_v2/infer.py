"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.texture2albedo_v2.infer", run_name="__main__", alter_sys=True
    )
