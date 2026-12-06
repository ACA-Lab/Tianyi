"""Run FLUX Korea Palace LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("openfree_flux_korea_palace", __doc__, fp32_t5=True)
