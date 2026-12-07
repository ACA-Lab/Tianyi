"""Score a continuation with Gemma 3 12B IT QAT on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.gemma_3_12b_it_qat.infer", run_name="__main__", alter_sys=True
    )
