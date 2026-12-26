"""Animate a reference image with LTXV 0.9.6 Distilled Q4_K_M on MLU590."""

from tianyi.platforms.MLU_590.comfy_ltx_legacy import generate

if __name__ == "__main__":
    generate(
        "ltxv_096_distilled_q4_k_m", __doc__, server_module=f"{__package__}.server"
    )
