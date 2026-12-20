"""Run Replicant test01 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_single_file

if __name__ == "__main__":
    run_single_file("replicant_test01", __doc__)
