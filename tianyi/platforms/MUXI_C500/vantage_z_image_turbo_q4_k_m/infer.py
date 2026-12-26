"""Run Vantage Z-Image-Turbo Q4_K_M on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.vantage_z_image_turbo_q4_k_m.infer", run_name="__main__")
