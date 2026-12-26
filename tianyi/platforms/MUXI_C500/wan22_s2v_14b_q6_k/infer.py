"""Generate a talking-head video with Wan2.2 S2V Q6_K on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.wan22_s2v_14b_q6_k.infer",
        run_name="__main__",
    )
