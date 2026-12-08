"""Animate a reference image with HunyuanVideo 1.5 Q4_K_S on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.hunyuan_video15_720p_i2v_q4_k_s.infer",
        run_name="__main__",
        alter_sys=True,
    )
