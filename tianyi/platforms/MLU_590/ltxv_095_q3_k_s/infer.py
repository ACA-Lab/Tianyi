"""Animate a reference image with LTXV 0.9.5 Q3_K_S on MLU590."""

from tianyi.platforms.MLU_590.comfy_ltx_legacy import generate

if __name__ == "__main__":
    generate("ltxv_095_q3_k_s", __doc__)
