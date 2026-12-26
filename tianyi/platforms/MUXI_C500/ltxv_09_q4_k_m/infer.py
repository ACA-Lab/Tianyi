"""Animate a reference image with LTXV 0.9 Q4_K_M on MetaX C500."""

from tianyi.platforms.MUXI_C500.ltxv_gguf import run_ltxv_gguf

if __name__ == "__main__":
    run_ltxv_gguf("ltxv_09_q4_k_m", __doc__)
