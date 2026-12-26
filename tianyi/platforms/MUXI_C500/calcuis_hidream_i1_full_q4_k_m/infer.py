"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.calcuis_hidream_i1_full_q4_k_m.infer",
        run_name="__main__",
        alter_sys=True,
    )
