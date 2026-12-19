"""Generate an image with Cozy Book 800 on MLU590."""

from functools import partial

from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline
from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run

if __name__ == "__main__":
    run("cozy_book_800", __doc__, partial(load_with_cpu_rope, loader=load_pipeline))
