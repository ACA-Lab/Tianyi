"""Generate an image with Winslow Homer on MLU590."""

from functools import partial

from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline
from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run

if __name__ == "__main__":
    run(
        "openfree_flux_winslow_homer",
        __doc__,
        partial(load_with_cpu_rope, loader=load_pipeline),
    )
