"""Animate a reference image with LTXV 0.9 Q4_K_M on MLU590."""

from tianyi.platforms.MLU_590.comfy_ltx_legacy import generate

if __name__ == "__main__":
    generate("ltxv_09_q4_k_m", __doc__)
