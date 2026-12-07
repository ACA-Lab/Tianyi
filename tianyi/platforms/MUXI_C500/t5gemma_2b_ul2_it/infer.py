"""Score a continuation with T5Gemma 2B-2B UL2 IT on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.t5gemma_2b_ul2_it.infer", run_name="__main__", alter_sys=True
    )
