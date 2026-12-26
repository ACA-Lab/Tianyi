"""Animate a reference image with LTXV 0.9.5 Q3_K_S on MetaX C500."""

from tianyi.platforms.MUXI_C500.ltxv_gguf import run_ltxv_gguf

if __name__ == "__main__":
    run_ltxv_gguf("ltxv_095_q3_k_s", __doc__)
