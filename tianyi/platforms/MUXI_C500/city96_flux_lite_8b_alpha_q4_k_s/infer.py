"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.city96_flux_lite_8b_alpha_q4_k_s.infer",
        run_name="__main__",
        alter_sys=True,
    )
