"""Run Canopus FLUX UltraRealism 2.0 on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("canopus_flux_ultrarealism_2", __doc__, fp32_t5=True)
