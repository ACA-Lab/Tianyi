"""Generate images with Chroma Unlocked v50 Q8_0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.chroma_unlocked_v50_q8_0.infer", run_name="__main__")
