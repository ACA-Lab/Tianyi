"""Generate a 512 × 512 image with the FLUX Morgenstern LoRA on MLU590."""

import sys

from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline
from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run


def load_morgenstern(config):
    # Keep Transformers' T5LayerNorm so it rounds to BF16 before applying the weight.
    sys.modules["apex.normalization"] = None
    return load_with_cpu_rope(config, loader=load_pipeline)


if __name__ == "__main__":
    run("openfree_flux_morgenstern", __doc__, load_morgenstern)
