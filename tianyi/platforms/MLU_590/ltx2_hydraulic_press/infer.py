"""Run the LTX-2 Hydraulic Press LoRA on the 19B FP8 checkpoint on MLU590."""

from tianyi.platforms.MLU_590.comfy_ltx import run_fp8

if __name__ == "__main__":
    run_fp8("ltx2_hydraulic_press", __doc__)
