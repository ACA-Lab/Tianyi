"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.wav2vec2_base_960h.infer", run_name="__main__", alter_sys=True
    )
