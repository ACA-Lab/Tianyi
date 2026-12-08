"""Animate an image with SkyReels-V2 I2V 540P Q3_K_S on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.skyreels_v2_i2v_540p_q3_k_s.infer",
        run_name="__main__",
        alter_sys=True,
    )
