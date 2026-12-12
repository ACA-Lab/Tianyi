"""Run Z-Image-Turbo Q4_K_S on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.jayn7_z_image_turbo_q4_k_s.infer", run_name="__main__")
