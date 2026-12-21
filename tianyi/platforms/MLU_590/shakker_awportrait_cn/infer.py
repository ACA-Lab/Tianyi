"""Generate an image with the AWPortraitCN LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("shakker_awportrait_cn", __doc__)
